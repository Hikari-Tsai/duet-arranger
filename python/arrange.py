"""Turn a solo song into a duet part sheet (A / B / AB per lyric line) for KTV subtitles.

Nobody edits the result, so the arrangement is chosen by an exact search under rules instead of
being predicted line by line:
  * a chorus model scores each line for "both sing here" (lyrics + timing only, no audio needed;
    trained on the audio-route duets, data/train/audio_auto_all.jsonl)
  * dynamic programming picks runs of lines (A, B or AB) that keep solo turns long enough, switch
    at pauses and section ends rather than mid-phrase, and sing the chorus together
  * two Lagrange weights are tuned per song so that A and B sing about the same number of seconds
    (AB counts for both) and the chorus share stays in a set range
  * a final check; if a song fails it, a plain template (sections alternate, repeated blocks AB) is
    used when that does better.
Songs without timing get line durations estimated from the character count.

  python -m duet.arrange train              # chorus model -> data/models/arrange_chorus.pkl (+ CV AUC)
  python -m duet.arrange eval               # 22 checked duets: arranger vs template vs the real parts
  python -m duet.arrange eval --no_time     # same, with the timing thrown away
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np



def pause_sections(times) -> list[int]:
    """Split a song into sections at long pauses (same as duet.ab_detect.sections)."""
    gaps = [max(0.0, times[i][0] - times[i - 1][1]) for i in range(1, len(times))]
    pos = [g for g in gaps if g > 0]
    cut = max(2.5, 2 * float(np.median(pos))) if pos else 2.5
    sec, out = 0, [0]
    for g in gaps:
        sec += g >= cut
        out.append(sec)
    return out

TRAIN = Path("data/train")
MODEL = Path("data/models/arrange_chorus.pkl")
OUT = Path("data/arrange")
KANA = re.compile(r"[぀-ヿ]")
CHARS_PER_S = {"zh": 3.0, "ja": 5.0}  # replaced by the medians of the training songs in `train`


@dataclass
class Rules:
    min_solo_s: float = 6.0       # shortest solo turn
    min_ab_s: float = 4.0         # shortest stretch sung together
    max_solo_s: float = 24.0      # longer solo turns are penalised (the other singer idles)
    max_span_lines: int = 32
    balance_tol: float = 0.05     # |A - B| / (A + B), in sung seconds
    ab_range: tuple = (0.15, 0.40)  # share of sung seconds that is AB
    half_tol: float = 0.35        # balance of each half of the song (checked, not optimised)
    switch_cost: float = 1.0
    section_bonus: float = 0.8    # switching where a section ends is cheaper
    pause_bonus: float = 0.6      # ... or after a pause of >= 1 s
    tight_cost: float = 0.8       # ... and dearer when the next line follows without a break
    same_solo_cost: float = 0.3   # A, AB, A: the same singer again after a shared stretch
    short_cost: float = 8.0
    long_cost: float = 0.5        # per second above max_solo_s


# ------------------------------------------------------------------ song preparation
def lang_of(texts) -> str:
    return "ja" if sum(bool(KANA.search(t)) for t in texts) > 0.3 * max(1, len(texts)) else "zh"


def prep(texts: list[str], times: list | None = None, sections: list[int] | None = None,
         lang: str | None = None) -> dict:
    """times: [start, end] per line or None. sections: e.g. blank-line blocks of a lyric file."""
    lang = lang or lang_of(texts)
    n = len(texts)
    has_time = bool(times) and all(t is not None for t in times)
    if has_time:
        dur = np.array([max(0.3, e - s) for s, e in times])
        gap = np.array([0.0] + [times[i][0] - times[i - 1][1] for i in range(1, n)])
        sec = sections if sections is not None else pause_sections(times)
    else:
        rate = CHARS_PER_S.get(lang, 3.0)
        dur = np.array([max(1.0, len(re.sub(r"\s", "", t)) / rate) for t in texts])
        gap = np.full(n, np.nan)
        sec = sections if sections is not None else [0] * n
    return {"texts": texts, "times": times if has_time else None, "dur": dur, "gap": gap,
            "sections": list(sec), "lang": lang, "has_time": has_time}


def _bigrams(t: str) -> set:
    t = re.sub(r"[\s,.!?，。！？、…~～'\"「」]", "", t.lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} or {t}


def sim_matrix(texts) -> np.ndarray:
    g = [_bigrams(t) for t in texts]
    n = len(g)
    s = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = len(g[i] | g[j])
            s[i, j] = s[j, i] = len(g[i] & g[j]) / u if u else 0.0
    return s


def stripes(s: np.ndarray, thr=0.6) -> tuple[np.ndarray, np.ndarray]:
    """For each line: length of the longest repeated block through it (diagonal run of similar
    line pairs, i.e. the same lines in the same order elsewhere), and how many times it repeats."""
    n = len(s)
    best, count = np.zeros(n), np.zeros(n)
    hit = s > thr
    for off in range(1, n):
        run = []
        for i in range(n - off):
            if hit[i, i + off]:
                run.append(i)
            if run and (not hit[i, i + off] or i == n - off - 1):
                L = len(run)
                for k in run:
                    for a in (k, k + off):
                        best[a] = max(best[a], L)
                        if L >= 2:
                            count[a] += 1
                run = []
    return best, count


FEATS = ["rel_pos", "rel_time", "sec_rel", "pos_in_sec", "sec_len", "sec_first", "sec_last", "char_len",
         "max_sim", "n_near", "n_exact", "stripe", "stripe_count", "sec_rep_frac", "nb_stripe",
         "occ_rank", "is_last_occ", "log_dur", "gap_prev", "gap_next", "same_start", "has_time", "ja"]


def features(song: dict) -> np.ndarray:
    texts, dur, gap, secs = song["texts"], song["dur"], song["gap"], np.array(song["sections"])
    n = len(texts)
    s = sim_matrix(texts)
    st, sc = stripes(s)
    near = (s > 0.6).sum(1)
    exact = np.array([sum(u == t for u in texts) - 1 for t in texts])
    rep = st >= 2
    t_cum = np.concatenate([[0], np.cumsum(dur)])
    X = np.zeros((n, len(FEATS)), np.float32)
    nsec = secs.max() + 1 if n else 1
    for i in range(n):
        idx = np.where(secs == secs[i])[0]
        j = int(np.where(idx == i)[0][0])
        sims = np.where(s[i] > 0.6)[0]
        occ = np.sort(np.concatenate([sims, [i]]))
        rank = int(np.where(occ == i)[0][0])
        gp = gap[i] if i and not np.isnan(gap[i]) else 3.0
        gn = gap[i + 1] if i < n - 1 and not np.isnan(gap[i + 1]) else 3.0
        nb = st[max(0, i - 2):i + 3].mean()
        X[i] = [i / max(1, n - 1), t_cum[i] / max(1e-6, t_cum[-1]), secs[i] / max(1, nsec - 1),
                j / max(1, len(idx) - 1), len(idx) / 10, j == 0, j == len(idx) - 1, len(texts[i]) / 20,
                s[i].max() if n > 1 else 0, near[i], exact[i], st[i], sc[i], rep[idx].mean(), nb,
                rank / max(1, len(occ) - 1), float(len(occ) > 1 and rank == len(occ) - 1),
                math.log(dur[i]), math.log1p(min(max(gp, 0), 30)), math.log1p(min(max(gn, 0), 30)),
                float(song["has_time"] and i > 0 and abs(song["times"][i][0] - song["times"][i - 1][0]) < 0.05),
                float(song["has_time"]), float(song["lang"] == "ja")]
    return X


# ------------------------------------------------------------------ chorus model
def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def record_song(r: dict, no_time=False) -> dict:
    L = r["lines"]
    times = None if no_time else [l["time"] for l in L]
    song = prep([l["text"] for l in L], times, None if no_time else [l["section"] for l in L], r.get("lang"))
    song["labels"] = [l["label"] for l in L]
    song["song_id"] = r["song_id"]
    return song


def fit(songs):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = np.vstack([features(s) for s in songs])
    y = np.concatenate([[l == "AB" for l in s["labels"]] for s in songs])
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0).fit(X, y)


def p_chorus(model, song) -> np.ndarray:
    return model.predict_proba(features(song))[:, 1]


def training_songs(no_time_share=0.3, exclude=()):
    """auto-v2 labels as ground truth; a share of the songs is also added without timing so the
    model works on bare lyrics."""
    out = []
    for k, r in enumerate(load_jsonl(TRAIN / "audio_auto_all.jsonl")):
        if r["song_id"] in exclude:
            continue
        out.append(record_song(r))
        if (k * 7919) % 100 < no_time_share * 100:
            out.append(record_song(r, no_time=True))
    return out


def chars_per_s() -> dict:
    rates = {"zh": [], "ja": []}
    for r in load_jsonl(TRAIN / "audio_auto_all.jsonl"):
        lg = r.get("lang") or "zh"
        for l in r["lines"]:
            d = l["time"][1] - l["time"][0]
            if d > 0.5:
                rates.setdefault(lg, []).append(len(re.sub(r"\s", "", l["text"])) / d)
    return {k: round(float(np.median(v)), 2) for k, v in rates.items() if v}


# ------------------------------------------------------------------ arrangement search
LAB = ("A", "B", "AB")


@dataclass
class Result:
    labels: list
    stats: dict = field(default_factory=dict)
    method: str = "dp"


def switch_costs(song, R: Rules) -> np.ndarray:
    n = len(song["texts"])
    c = np.full(n, R.switch_cost)
    secs = song["sections"]
    for i in range(1, n):
        if secs[i] != secs[i - 1]:
            c[i] -= R.section_bonus
        g = song["gap"][i]
        if not np.isnan(g):
            if g >= 1.0:
                c[i] -= R.pause_bonus
            elif g < 0.15:
                c[i] += R.tight_cost
    return c


def solve(song, p_ab, R: Rules, lam: float, mu: float) -> list[str]:
    """Exact DP over runs. State: (end line, label of the last run, last solo singer)."""
    n = len(p_ab)
    dur = song["dur"]
    cd = np.concatenate([[0], np.cumsum(dur)])
    eps = 1e-3
    e_ab = np.concatenate([[0], np.cumsum(-np.log(np.clip(p_ab, eps, 1)))])
    e_so = np.concatenate([[0], np.cumsum(-np.log(np.clip(1 - p_ab, eps, 1)))])
    sw = switch_costs(song, R)
    INF = float("inf")
    # best[j][(y, last_solo)] = (cost, back pointer)
    best = [dict() for _ in range(n + 1)]
    best[0][(None, None)] = (0.0, None)
    for j in range(1, n + 1):
        for i in range(max(0, j - R.max_span_lines), j):
            if not best[i]:
                continue
            secs = cd[j] - cd[i]
            for y in LAB:
                if y == "AB":
                    c = e_ab[j] - e_ab[i] + mu * secs
                    if secs < R.min_ab_s and not (i == 0 or j == n):
                        c += R.short_cost
                else:
                    c = e_so[j] - e_so[i] + (lam if y == "A" else -lam) * secs
                    if secs < R.min_solo_s:
                        c += R.short_cost + (R.min_solo_s - secs)
                    if secs > R.max_solo_s:
                        c += R.long_cost * (secs - R.max_solo_s)
                for (py, pl), (pc, _) in best[i].items():
                    if py == y:
                        continue
                    cc = pc + c + (sw[i] if i else 0.0)
                    nl = pl
                    if y != "AB":
                        if pl == y and py == "AB":
                            cc += R.same_solo_cost
                        nl = y
                    key = (y, nl)
                    if cc < best[j].get(key, (INF,))[0]:
                        best[j][key] = (cc, (i, py, pl))
    key = min(best[n], key=lambda k: best[n][k][0])
    labels, j = [None] * n, n
    while j > 0:
        _, (i, py, pl) = best[j][key]
        labels[i:j] = [key[0]] * (j - i)
        j, key = i, (py, pl)
    return labels


def seconds(labels, dur):
    a = sum(d for d, l in zip(dur, labels) if l in ("A", "AB"))
    b = sum(d for d, l in zip(dur, labels) if l in ("B", "AB"))
    ab = sum(d for d, l in zip(dur, labels) if l == "AB")
    return a, b, ab


def describe(song, labels, R: Rules) -> dict:
    dur, gap, n = song["dur"], song["gap"], len(labels)
    a, b, ab = seconds(labels, dur)
    tot = float(dur.sum())
    runs, start = [], 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[start]:
            runs.append((labels[start], float(dur[start:i].sum()), start, i))
            start = i
    solo = [r[1] for r in runs if r[0] != "AB"]
    inner_solo = [r[1] for r in runs if r[0] != "AB" and r[2] > 0 and r[3] < n]
    sw_idx = [r[2] for r in runs[1:]]
    half = []
    mid = np.searchsorted(np.cumsum(dur), tot / 2)
    for sl in (slice(0, mid), slice(mid, n)):
        ha, hb, _ = seconds(labels[sl], dur[sl])
        half.append(abs(ha - hb) / max(1e-6, ha + hb))
    st = {
        "balance": abs(a - b) / max(1e-6, a + b), "a_s": a, "b_s": b,
        "ab_share": ab / max(1e-6, tot), "n_switch": len(sw_idx),
        "switch_per_min": len(sw_idx) / max(1e-6, tot / 60),
        "min_solo_s": min(inner_solo or solo or [0]),
        "short_solo": sum(s < R.min_solo_s for s in inner_solo),
        "max_solo_s": max(solo or [0]), "half_balance": max(half),
        "switch_at_section": float(np.mean([song["sections"][i] != song["sections"][i - 1] for i in sw_idx])) if sw_idx else 0.0,
    }
    if song["has_time"]:
        st["switch_tight"] = float(np.mean([gap[i] < 0.15 for i in sw_idx])) if sw_idx else 0.0
        st["switch_pause"] = float(np.mean([gap[i] >= 1.0 for i in sw_idx])) if sw_idx else 0.0
    st["problems"] = problems(st, R)
    return st


def problems(st, R: Rules) -> list[str]:
    out = []
    if st["balance"] > 2 * R.balance_tol:
        out.append("balance")
    if not (R.ab_range[0] - 0.05 <= st["ab_share"] <= R.ab_range[1] + 0.05):
        out.append("ab_share")
    if st["short_solo"]:
        out.append("short_solo")
    if st["half_balance"] > R.half_tol:
        out.append("half_balance")
    if st["max_solo_s"] > 2 * R.max_solo_s:
        out.append("long_solo")
    return out


def tune(song, p_ab, R: Rules) -> list[str]:
    """Pick the AB weight mu (chorus share inside R.ab_range), then the A/B weight lam (balance)."""
    def balanced(mu):
        lo, hi, best = -2.0, 2.0, None
        for _ in range(14):
            lam = (lo + hi) / 2
            lab = solve(song, p_ab, R, lam, mu)
            a, b, _ = seconds(lab, song["dur"])
            bal = (a - b) / max(1e-6, a + b)
            if best is None or abs(bal) < abs(best[0]):
                best = (bal, lab)
            if abs(bal) <= R.balance_tol:
                break
            if bal > 0:   # A sings more: make A dearer
                lo = lam
            else:
                hi = lam
        return best[1]

    tot = song["dur"].sum()
    mu, lab = 0.0, balanced(0.0)
    share = seconds(lab, song["dur"])[2] / tot
    if share > R.ab_range[1] or share < R.ab_range[0]:
        lo, hi = (0.0, 3.0) if share > R.ab_range[1] else (-3.0, 0.0)
        for _ in range(7):
            mu = (lo + hi) / 2
            lab = balanced(mu)
            share = seconds(lab, song["dur"])[2] / tot
            if R.ab_range[0] <= share <= R.ab_range[1]:
                break
            if share > R.ab_range[1]:
                lo = mu
            else:
                hi = mu
    return lab


def template(song, p_ab, R: Rules) -> list[str]:
    """Fallback: sections alternate A / B; lines of repeated blocks with a high chorus score are AB."""
    out, who = [], "A"
    secs = song["sections"]
    for i in range(len(p_ab)):
        if i and secs[i] != secs[i - 1]:
            who = "B" if who == "A" else "A"
        out.append("AB" if p_ab[i] > 0.5 else who)
    return out


def repair(song, labels, R: Rules, rounds=30) -> list[str]:
    """Greedy fine-tuning after the search: move a switch between two solo turns by one line when
    that evens out A and B (whole song and each half) without breaking a rule or switching mid-phrase."""
    sw = switch_costs(song, R)

    def score(lab):
        st = describe(song, lab, R)
        return (len(st["problems"]), st["balance"] + 0.3 * st["half_balance"]
                + 0.02 * sum(sw[i] for i in range(1, len(lab)) if lab[i] != lab[i - 1]))

    cur, cs = list(labels), score(labels)
    for _ in range(rounds):
        best = None
        for i in range(1, len(cur)):
            a, b = cur[i - 1], cur[i]
            if a == b or "AB" in (a, b):
                continue
            for new in ([b], [a]):   # line i-1 joins the next turn, or line i joins the previous one
                cand = list(cur)
                if new == [b]:
                    cand[i - 1] = b
                else:
                    cand[i] = a
                c = score(cand)
                if c < cs and (best is None or c < best[0]):
                    best = (c, cand)
        if best is None:
            break
        cs, cur = best
    return cur


def arrange(song: dict, p_ab, R: Rules | None = None) -> Result:
    R = R or Rules()
    lab = repair(song, tune(song, np.asarray(p_ab), R), R)
    res = Result(lab, describe(song, lab, R), "dp")
    if res.stats["problems"]:
        t = template(song, p_ab, R)
        ts = describe(song, t, R)
        if len(ts["problems"]) < len(res.stats["problems"]):
            res = Result(t, ts, "template")
    return res


# ------------------------------------------------------------------ CLI
def cmd_train(a):
    from sklearn.metrics import roc_auc_score

    CHARS_PER_S.update(chars_per_s())
    gold = load_jsonl(TRAIN / "audio_gold.jsonl")
    ys, ps, ps_nt = [], [], []
    for k in range(5):
        test = load_jsonl(TRAIN / f"folds/gold_{k}.jsonl")
        m = fit(training_songs(exclude={r["song_id"] for r in test}))
        for r in test:
            s, s_nt = record_song(r), record_song(r, no_time=True)
            ys += [l == "AB" for l in s["labels"]]
            ps += list(p_chorus(m, s))
            ps_nt += list(p_chorus(m, s_nt))
        print(f"fold {k} done", flush=True)
    cv = {"auc_chorus": roc_auc_score(ys, ps), "auc_chorus_no_time": roc_auc_score(ys, ps_nt), "n_gold": len(gold)}
    print(json.dumps(cv, indent=1))
    m = fit(training_songs())
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_bytes(pickle.dumps({"model": m, "feats": FEATS, "chars_per_s": dict(CHARS_PER_S), "cv": cv}))
    print("->", MODEL)


def cmd_eval(a):
    from duet.metrics import evaluate  # training project only

    R = Rules()
    bundle = pickle.loads(MODEL.read_bytes())
    CHARS_PER_S.update(bundle["chars_per_s"])
    rows, out = [], {}
    for k in range(5):
        test = load_jsonl(TRAIN / f"folds/gold_{k}.jsonl")
        m = fit(training_songs(exclude={r["song_id"] for r in test}))   # never trained on the test song
        for r in test:
            s = record_song(r, no_time=a.no_time)
            p = p_chorus(m, s)
            res = arrange(s, p, R)
            tpl = template(s, p, R)
            ref = s["labels"]
            ev = evaluate([ref], [res.labels])
            row = {"song_id": s["song_id"], "title": r.get("title"), "method": res.method,
                   "arranged": res.stats, "template": describe(s, tpl, R), "original": describe(s, ref, R),
                   "agree_perm_acc": ev["perm_acc"], "agree_switch_f1": ev["switch_f1"], "agree_f1_AB": ev["f1_AB"]}
            rows.append(row)
            out[s["song_id"]] = {"title": r.get("title"), "texts": s["texts"], "times": s["times"],
                                 "original": ref, "arranged": res.labels, "template": tpl,
                                 "p_ab": [round(float(x), 3) for x in p], "line_no": [l.get("line_no") for l in r["lines"]]}
        print(f"fold {k} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_no_time" if a.no_time else ""
    (OUT / f"eval{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"arrangements{tag}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    keys = ["balance", "ab_share", "switch_per_min", "min_solo_s", "short_solo", "max_solo_s", "half_balance",
            "switch_at_section", "switch_tight", "switch_pause"]
    print(f"{'':10s}" + "".join(f"{k[:13]:>14s}" for k in keys) + f"{'problems':>10s}")
    for src in ("arranged", "template", "original"):
        vals = [np.mean([r[src].get(k, np.nan) for r in rows]) for k in keys]
        nprob = sum(bool(r[src]["problems"]) for r in rows)
        print(f"{src:10s}" + "".join(f"{v:14.3f}" for v in vals) + f"{nprob:>7d}/{len(rows)}")
    print("fallback to template:", sum(r["method"] == "template" for r in rows))
    print("agreement with the real parts: perm_acc %.3f  switch_f1 %.3f  f1_AB %.3f" % tuple(
        np.mean([r[k] for r in rows]) for k in ("agree_perm_acc", "agree_switch_f1", "agree_f1_AB")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--no_time", action="store_true")
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
