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

  (training and eval need the private training data of the duet-lyrics-splitter project)
  python -m duet.arrange train              # chorus model -> data/models/arrange_chorus.pkl (+ CV AUC)
  python -m duet.arrange eval               # 22 checked duets: arranger vs template vs the real parts
  python -m duet.arrange eval --no_time     # same, with the timing thrown away
  python python/arrange.py run song.lrc -o song.duet.ass   # arrange a lyrics / subtitle file with the
                                            # published ONNX model (downloaded from Hugging Face)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

try:
    from duet import lyric_formats
except ImportError:  # standalone copy (python/ folder of the duet-arranger release)
    import lyric_formats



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
MODEL = Path("data/models/arrange_chorus.pkl")   # chorus model (+ switch model since 2026-12-01)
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
    pause_bonus: float = 1.5      # ... or after a pause of >= 1 s (0.6 before 2026-12-01)
    tight_cost: float = 2.5       # ... and dearer when the next line follows without a break (was 0.8)
    same_solo_cost: float = 0.3   # A, AB, A: the same singer again after a shared stretch
    short_cost: float = 8.0
    long_cost: float = 0.5        # per second above max_solo_s
    # search settings; arrange() raises them when a check fails (see ESCALATE)
    lam_range: float = 2.0
    lam_iters: int = 14
    mu_range: float = 3.0
    mu_iters: int = 7
    half_weight: float = 0.3
    max_attempts: int = 4
    split_halves: bool = False    # balance each half of the song with its own weight
    # learned switch places: the rule costs are moved by switch_weight x (logit P(switch) - logit of
    # the average switch rate); 0 = rules only
    switch_weight: float = 1.0      # only used when the song has "p_sw" (switch model output)
    switch_base_rate: float = 0.25   # set from the model's config.json
    # repeated lyrics (e.g. every chorus) should get the same parts, or A/B swapped; weight of the
    # share of repeated lines that break this, in the fine-tuning score (0 = off)
    consistency_weight: float = 0.5


def _short_turns(R: Rules, tot: float) -> dict:
    """In a short song one solo turn can cover half the song, and the A/B weight then just hands
    the whole song to one singer; shorter turns (about a sixth of the song) force them to alternate."""
    return {"max_solo_s": min(R.max_solo_s, max(1.5 * R.min_solo_s, tot / 6))}


# What to strengthen when a check fails. Only costs and search ranges change, never the checks.
ESCALATE = {
    "balance": lambda R, tot: {"lam_range": R.lam_range * 4, "lam_iters": R.lam_iters + 6, "split_halves": True,
                               **_short_turns(R, tot)},
    "ab_share": lambda R, tot: {"mu_range": R.mu_range * 3, "mu_iters": R.mu_iters + 4},
    "short_solo": lambda R, tot: {"short_cost": R.short_cost * 3},
    "long_solo": lambda R, tot: {"long_cost": R.long_cost * 3},
    "half_balance": lambda R, tot: {"half_weight": R.half_weight * 3, "split_halves": True, **_short_turns(R, tot)},
}


def RELAX(R: Rules) -> dict:
    """When stronger costs are not enough (mostly short songs): shorten the minimum turn, at most
    twice. This does change the checks."""
    return {"min_solo_s": max(3, R.min_solo_s * 0.67), "min_ab_s": max(2, R.min_ab_s * 0.67)}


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


# ------------------------------------------------------------------ switch places (boundaries)
END_ZH = re.compile(r"[了吧呢嗎吗啊呀喔哦啦嘛耶唷哟呐嗯]$")
END_JA = re.compile(r"[よねのかわさぞぜなや]$")
START_CONJ = re.compile(r"^(但|可是|而|因為|因为|所以|就|卻|却|還|还|也|如果|只是|然後|然后|不過|不过|于是|於是|でも|だけど|だから|そして)")
FIRST = re.compile(r"我|僕|俺|私|あたし|うち")
SECOND = re.compile(r"你|妳|君|あなた|お前")
BFEATS = ["sim_prev", "rep_change", "gap", "gap_rel", "gap_rank", "overlap", "sec_change", "t_in_sec", "pos_in_sec",
          "pos_mod2", "pos_mod4", "len_ratio", "dur_prev", "dur_next", "end_particle", "end_question", "start_conj",
          "first_prev", "first_next", "second_prev", "second_next", "rhyme_prev2", "same_end_char", "lines_left_sec"]
SW_FEATS = [f"prev_{f}" for f in FEATS] + [f"next_{f}" for f in FEATS] + BFEATS


def boundary_features(song: dict, X: np.ndarray | None = None) -> np.ndarray:
    """Input of the switch model. Row k describes the boundary between line k and line k+1."""
    texts, dur, gap, secs = song["texts"], song["dur"], song["gap"], np.array(song["sections"])
    n = len(texts)
    X = features(song) if X is None else X
    s = sim_matrix(texts)
    st, _ = stripes(s)
    pos_gaps = [g for g in gap[1:] if not np.isnan(g) and g > 0]
    med = float(np.median(pos_gaps)) if pos_gaps else np.nan
    valid = np.array([g for g in gap[1:] if not np.isnan(g)])
    rows = []
    sec_start_t, t = 0.0, 0.0
    for i in range(1, n):
        a, b = texts[i - 1], texts[i]
        t += dur[i - 1]
        if secs[i] != secs[i - 1]:
            sec_start_t = t
        idx = np.where(secs == secs[i])[0]
        j = int(np.where(idx == i)[0][0])
        g = gap[i]
        has = not np.isnan(g)
        ea, eb = a[-1:], b[-1:]
        e2 = texts[i - 2][-1:] if i >= 2 else ""
        rows.append(np.concatenate([X[i - 1], X[i], [
            s[i - 1, i], float(st[i] >= 2) - float(st[i - 1] >= 2),
            min(max(g, -2), 10) if has else np.nan, g / med if has and med and med > 0 else np.nan,
            float((valid <= g).mean()) if has and len(valid) else np.nan, float(has and g < 0),
            float(secs[i] != secs[i - 1]), t - sec_start_t, j, j % 2, j % 4,
            len(b) / max(1, len(a)), math.log(dur[i - 1]), math.log(dur[i]),
            float(bool(END_ZH.search(a) or END_JA.search(a))), float(bool(re.search(r"[?？]$", a))),
            float(bool(START_CONJ.search(b))),
            float(bool(FIRST.search(a))), float(bool(FIRST.search(b))),
            float(bool(SECOND.search(a))), float(bool(SECOND.search(b))),
            float(bool(ea) and ea == e2), float(bool(ea) and ea == eb), len(idx) - j,
        ]]))
    return np.array(rows, dtype=np.float32).reshape(-1, len(SW_FEATS))


def switch_targets(labels) -> np.ndarray:
    return np.array([labels[i] != labels[i - 1] for i in range(1, len(labels))])


def fit_switch(songs):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = np.vstack([boundary_features(s) for s in songs])
    y = np.concatenate([switch_targets(s["labels"]) for s in songs])
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0).fit(X, y)


def p_switch(model, song) -> np.ndarray:
    """P(the singer changes at line i) per line; 0.0 for the first line."""
    if len(song["texts"]) < 2:
        return np.zeros(len(song["texts"]))
    return np.concatenate([[0.0], model.predict_proba(boundary_features(song))[:, 1]])


# ------------------------------------------------------------------ repeated lyrics
def repeat_pairs(song, thr=0.6, max_pairs=40) -> list[tuple[int, int, int]]:
    """(i, j, L): lines i..i+L-1 come back as lines j..j+L-1 (same lines in the same order, L >= 2).
    Same scan as stripes(); the longest blocks first."""
    if "_pairs" in song:
        return song["_pairs"]
    s = sim_matrix(song["texts"])
    n, out = len(s), []
    for off in range(1, n):
        run = []
        for i in range(n - off):
            hit = s[i, i + off] > thr
            if hit:
                run.append(i)
            if run and (not hit or i == n - off - 1):
                if len(run) >= 2:
                    out.append((run[0], run[0] + off, len(run)))
                run = []
    out.sort(key=lambda r: (-r[2], r[0], r[1]))
    song["_pairs"] = out[:max_pairs]
    return song["_pairs"]


SWAP = {"A": "B", "B": "A", "AB": "AB"}


def inconsistency(song, labels) -> float:
    """Share of repeated lines whose parts differ from the earlier occurrence (A/B swap allowed)."""
    pairs = repeat_pairs(song)
    tot = bad = 0
    for i, j, L in pairs:
        same = sum(labels[i + k] != labels[j + k] for k in range(L))
        swap = sum(labels[i + k] != SWAP[labels[j + k]] for k in range(L))
        bad += min(same, swap)
        tot += L
    return bad / tot if tot else 0.0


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
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0).fit(X, y)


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
    adjusted: list = field(default_factory=list)   # checks that needed stronger costs
    relaxed: dict | None = None                     # minimum turn lengths actually used, if lowered


def switch_costs(song, R: Rules) -> np.ndarray:
    """Cost of a switch at line i (i >= 1): rules for sections and pauses, moved by the switch model."""
    if song.get("sw_cost") is not None:   # fixed costs (duet.switch_model experiments)
        return np.asarray(song["sw_cost"], dtype=float)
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
    p = song.get("p_sw")
    if p is not None and R.switch_weight:
        base = math.log(R.switch_base_rate / (1 - R.switch_base_rate))
        for i in range(1, n):
            q = min(max(float(p[i]), 1e-3), 1 - 1e-3)
            c[i] -= R.switch_weight * (math.log(q / (1 - q)) - base)
    return c


def solve(song, p_ab, R: Rules, lam, mu: float) -> list[str]:
    """Exact DP over runs. State: (end line, label of the last run, last solo singer).
    lam: one A/B weight, or (first-half weight, second-half weight, first line of the second half)."""
    n = len(p_ab)
    dur = song["dur"]
    cd = np.concatenate([[0], np.cumsum(dur)])
    lc = None
    if isinstance(lam, (tuple, list)):
        lc = np.concatenate([[0], np.cumsum([(lam[0] if k < lam[2] else lam[1]) * d for k, d in enumerate(dur)])])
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
                    w = lc[j] - lc[i] if lc is not None else lam * secs
                    c = e_so[j] - e_so[i] + (w if y == "A" else -w)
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


def half_mid(dur) -> int:
    """First line of the second half (by sung seconds)."""
    return int(np.searchsorted(np.cumsum(dur), float(np.sum(dur)) / 2))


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
    mid = half_mid(dur)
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
        "repeat_consistency": 1.0 - inconsistency(song, labels),
        "dur_s": tot,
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
    # halves are only checked when each half has room for two turns
    if st["half_balance"] > R.half_tol and st.get("dur_s", np.inf) >= 8 * R.min_solo_s:
        out.append("half_balance")
    if st["max_solo_s"] > 2 * R.max_solo_s:
        out.append("long_solo")
    return out


def tune(song, p_ab, R: Rules) -> list[str]:
    """Pick the AB weight mu (chorus share inside R.ab_range), then the A/B weight lam (balance)."""
    def balanced(mu):
        lo, hi, best = -R.lam_range, R.lam_range, None
        for _ in range(R.lam_iters):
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

    n, mid = len(p_ab), half_mid(song["dur"])

    def half_bal(lab, s0, s1):
        a, b, _ = seconds(lab[s0:s1], song["dur"][s0:s1])
        return (a - b) / max(1e-6, a + b)

    def balanced_halves(mu):
        """Each half gets its own weight; the halves are tuned in turn (3 rounds)."""
        lv, best = [0.0, 0.0], None
        for _ in range(3):
            for h in (0, 1):
                lo, hi = -R.lam_range, R.lam_range
                for _ in range(R.lam_iters):
                    v = (lo + hi) / 2
                    cand = [lv[0], v] if h else [v, lv[1]]
                    lab = solve(song, p_ab, R, (cand[0], cand[1], mid), mu)
                    b0, b1 = half_bal(lab, 0, mid), half_bal(lab, mid, n)
                    sc = max(abs(b0), abs(b1))
                    if best is None or sc < best[0]:
                        best = (sc, lab, cand)
                    bh = b1 if h else b0
                    if abs(bh) <= R.balance_tol:
                        break
                    if bh > 0:
                        lo = v
                    else:
                        hi = v
                lv = best[2]
            if best[0] <= R.balance_tol:
                break
        return best[1]

    pick = balanced_halves if R.split_halves else balanced
    tot = song["dur"].sum()
    mu, lab = 0.0, pick(0.0)
    share = seconds(lab, song["dur"])[2] / tot
    if share > R.ab_range[1] or share < R.ab_range[0]:
        lo, hi = (0.0, R.mu_range) if share > R.ab_range[1] else (-R.mu_range, 0.0)
        for _ in range(R.mu_iters):
            mu = (lo + hi) / 2
            lab = pick(mu)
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
    """Greedy fine-tuning after the search. Always: move a switch between two solo turns by one line
    when that evens out A and B (whole song and each half) without breaking a rule or switching
    mid-phrase. With consistency_weight: copy the parts of a repeated block onto its other occurrence
    (as they are, or A/B swapped), never failing a check that passed before. Only while a check fails: give a whole turn another part (A, B or
    AB), accepted only when it removes a failed check without failing a new one."""
    sw = switch_costs(song, R)

    def score(lab):
        st = describe(song, lab, R)
        c = 0.0
        for i in range(1, len(lab)):
            if lab[i] != lab[i - 1]:
                c += sw[i]
        v = st["balance"] + R.half_weight * st["half_balance"] + 0.02 * c
        if R.consistency_weight:
            v += R.consistency_weight * (1.0 - st["repeat_consistency"])
        return (len(st["problems"]), v), st["problems"]

    cur = list(labels)
    cs, cprob = score(cur)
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
                c, _ = score(cand)
                if c < cs and (best is None or c < best[0]):
                    best = (c, cand)
        if R.consistency_weight:
            for i, j, L in repeat_pairs(song):
                for src, dst in ((i, j), (j, i)):
                    for swap in (False, True):
                        cand = list(cur)
                        for k in range(L):
                            cand[dst + k] = SWAP[cur[src + k]] if swap else cur[src + k]
                        if cand == cur:
                            continue
                        c, prob = score(cand)
                        if c < cs and all(x in cprob for x in prob) and (best is None or c < best[0]):
                            best = (c, cand)
        if cs[0] > 0:
            start = 0
            for i in range(1, len(cur) + 1):
                if i < len(cur) and cur[i] == cur[start]:
                    continue
                for y in LAB:
                    if y == cur[start]:
                        continue
                    cand = list(cur)
                    cand[start:i] = [y] * (i - start)
                    c, prob = score(cand)
                    fixes = c[0] < cs[0] and all(x in cprob for x in prob)
                    if fixes and (best is None or c < best[0]):
                        best = (c, cand)
                start = i
        if best is None:
            break
        cs, cur = best
        cprob = describe(song, cur, R)["problems"]
    return cur


def rebalance(song, labels, R: Rules, rounds=30, max_len=12) -> list[str]:
    """Last resort when the two singers are still uneven (mostly very short songs, where the turn
    lengths and chorus share leave no balanced option): even singing time comes first. Give any
    stretch of up to `max_len` lines another part (A, B or AB), keeping the change that most
    improves (balance check passes, chorus share stays in range so it never turns into one long
    chorus, fewer failed checks, balance within the target, smoothness)."""
    sw = switch_costs(song, R)

    def key(lab):
        st = describe(song, lab, R)
        c = sum(sw[i] for i in range(1, len(lab)) if lab[i] != lab[i - 1])
        v = st["balance"] + R.half_weight * st["half_balance"] + 0.02 * c
        if R.consistency_weight:
            v += R.consistency_weight * (1.0 - st["repeat_consistency"])
        P = st["problems"]
        return ("balance" in P, "ab_share" in P, len(P), st["balance"] > R.balance_tol, v)

    cur = list(labels)
    cs = key(cur)
    n = len(cur)
    for _ in range(rounds):
        best = None
        for i in range(n):
            for j in range(i + 1, min(n, i + max_len) + 1):
                for y in LAB:
                    if all(x == y for x in cur[i:j]):
                        continue
                    cand = cur[:i] + [y] * (j - i) + cur[j:]
                    c = key(cand)
                    if c < cs and (best is None or c < best[0]):
                        best = (c, cand)
        if best is None:
            break
        cs, cur = best
    return cur


def _key(st):
    return (len(st["problems"]), st["balance"] + 0.3 * st["half_balance"])


def search(song, p_ab, R: Rules, adjusted: list) -> Result:
    res, cur = None, R
    tot = float(np.sum(song["dur"]))
    for k in range(R.max_attempts):
        lab = repair(song, tune(song, p_ab, cur), cur)
        st = describe(song, lab, R)
        if res is None or _key(st) < _key(res.stats):
            res = Result(lab, st, "dp+adjust" if k else "dp")
        if not st["problems"]:
            break
        nxt = cur
        for p in st["problems"]:
            nxt = replace(nxt, **ESCALATE[p](nxt, tot))
            if p not in adjusted:
                adjusted.append(p)
        cur = nxt
    return res


def arrange(song: dict, p_ab, R: Rules | None = None) -> Result:
    """When a check fails, the costs behind it are raised and the search runs again (`adjusted`
    lists those checks); if that is not enough, the minimum turn length is lowered (`relaxed`
    gives the values actually used); last, a plain template if it fails fewer checks."""
    R = R or Rules()
    p_ab = np.asarray(p_ab)
    adjusted: list = []
    res, used, Rr = search(song, p_ab, R, adjusted), R, R
    for _ in range(2):
        if not res.stats["problems"]:
            break
        Rr = replace(Rr, **RELAX(Rr))
        r2 = search(song, p_ab, Rr, adjusted)
        if len(r2.stats["problems"]) < len(res.stats["problems"]):
            res, used = Result(r2.labels, r2.stats, "dp+relax"), Rr
    res.relaxed = None if used is R else {"min_solo_s": used.min_solo_s, "min_ab_s": used.min_ab_s}
    if res.stats["problems"]:
        t = template(song, p_ab, R)
        ts = describe(song, t, R)
        if len(ts["problems"]) < len(res.stats["problems"]):
            res = Result(t, ts, "template")
    if "balance" in res.stats["problems"]:
        Rb = R if res.method == "template" else used
        lab = rebalance(song, res.labels, Rb)
        st = describe(song, lab, Rb)
        if "balance" not in st["problems"] or st["balance"] < res.stats["balance"]:
            res = Result(lab, st, res.method + "+rebalance")
            res.relaxed = None if Rb is R else {"min_solo_s": Rb.min_solo_s, "min_ab_s": Rb.min_ab_s}
            if "balance" not in adjusted:
                adjusted.append("balance")
    res.adjusted = adjusted
    return res


# ------------------------------------------------------------------ published model (ONNX)
HF_REPO = "aaatmy/duet-arranger"


class OnnxModels:
    """The published models (chorus.onnx, switch.onnx, config.json) from a folder or Hugging Face.
    Calling it gives P(chorus) per line; p_switch() gives P(switch) per line."""

    def __init__(self, model_dir: str | Path | None = None):
        import onnxruntime as ort

        def get(name):
            if model_dir is not None:
                return Path(model_dir) / name
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(HF_REPO, name))

        self.cfg = json.loads(get("config.json").read_text(encoding="utf-8"))
        if self.cfg["features"] != FEATS:
            raise ValueError("the model was trained on other features than this code computes")
        CHARS_PER_S.update(self.cfg["chars_per_s"])
        opts = {"providers": ["CPUExecutionProvider"]}
        self.sess = ort.InferenceSession(str(get("chorus.onnx")), **opts)
        self.switch = None
        if self.cfg.get("switch_features"):
            if self.cfg["switch_features"] != SW_FEATS:
                raise ValueError("the switch model was trained on other features than this code computes")
            self.switch = ort.InferenceSession(str(get("switch.onnx")), **opts)

    def __call__(self, song: dict) -> np.ndarray:
        out = self.sess.run([self.cfg["output"]], {self.cfg["input"]: features(song).astype(np.float32)})[0]
        return out[:, 1].astype(np.float64)

    def p_switch(self, song: dict):
        if self.switch is None or len(song["texts"]) < 2:
            return None
        out = self.switch.run([self.cfg["output"]], {self.cfg["switch_input"]: boundary_features(song)})[0]
        return np.concatenate([[0.0], out[:, 1].astype(np.float64)])


OnnxChorus = OnnxModels   # name used before 2026-12-01


def arrange_text(text: str, name: str = "", model=None, R: Rules | None = None) -> tuple[dict, Result]:
    """Lyrics or a subtitle file's text -> (song, Result). `name` (file name) helps detect the format."""
    model = model or OnnxModels()

    def est_dur(t):
        return max(1, len(re.sub(r"\s", "", t)) / CHARS_PER_S.get(lang_of([t]), 3.0))

    p = lyric_formats.parse(text, name, est_dur)
    if len(p["texts"]) < 4:
        raise ValueError("need at least 4 lyric lines")
    song = prep(p["texts"], p["times"], p["sections"])
    song["format"] = p["format"]
    R = R or Rules()
    p_sw = model.p_switch(song) if hasattr(model, "p_switch") else None
    if p_sw is not None:
        song["p_sw"] = p_sw
        R = replace(R, switch_base_rate=model.cfg["switch_base_rate"])
    return song, arrange(song, model(song), R)


def cmd_run(a):
    R = Rules(min_solo_s=a.min_solo, max_solo_s=a.max_solo, ab_range=(a.ab_min, a.ab_max))
    names = dict(zip(("A", "B", "AB"), a.names.split(",")))
    song, res = arrange_text(lyric_formats.read_text(a.input), Path(a.input).name, OnnxModels(a.model_dir), R)
    kind = (Path(a.output).suffix.lstrip(".").lower() if a.output else "txt") or "txt"
    body = lyric_formats.write(kind, song, res.labels, names)
    if body is None:
        raise SystemExit(f"cannot write .{kind}: the input has no timing (use .txt or .json)")
    if a.output:
        Path(a.output).write_text(body, encoding="utf-8")
    else:
        print(body, end="")
    st = res.stats
    msg = (f"A {st['a_s']:.0f} s, B {st['b_s']:.0f} s (diff {st['balance']:.1%}), chorus {st['ab_share']:.0%}, "
           f"{st['n_switch']} switches, repeats consistent {st['repeat_consistency']:.0%}, method {res.method}")
    if res.adjusted:
        msg += f"; adjusted for {', '.join(res.adjusted)}"
    if res.relaxed:
        msg += f"; shortest solo lowered to {res.relaxed['min_solo_s']:.1f} s"
    if st["problems"]:
        msg += f"; still failing: {', '.join(st['problems'])}"
    import sys
    print(msg, file=sys.stderr)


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
    songs = training_songs()
    m, ms = fit(songs), fit_switch(songs)
    rate = float(np.mean(np.concatenate([switch_targets(s["labels"]) for s in songs])))
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_bytes(pickle.dumps({"model": m, "feats": FEATS, "chars_per_s": dict(CHARS_PER_S), "cv": cv,
                                    "switch_model": ms, "switch_feats": SW_FEATS, "switch_base_rate": rate,
                                    "switch_cv": json.loads((OUT / "switch_cv.json").read_text())
                                    if (OUT / "switch_cv.json").exists() else None}))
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
    ap = argparse.ArgumentParser(description="Split a solo song into a balanced two-singer duet.")
    ap.add_argument("cmd", choices=["train", "eval", "run"])
    ap.add_argument("input", nargs="?", help="run: lyrics (.txt) or subtitles (.lrc / .srt / .vtt / .ass)")
    ap.add_argument("-o", "--output", help="run: output file; the extension picks the format "
                                           "(.lrc .srt .ass .txt .json); default: TXT to stdout")
    ap.add_argument("--model_dir", help="run: folder with chorus.onnx, switch.onnx, config.json (default: from HF)")
    ap.add_argument("--names", default="A,B,合", help="run: names written for A, B and the chorus")
    ap.add_argument("--min_solo", type=float, default=6.0, help="run: shortest solo turn (s)")
    ap.add_argument("--max_solo", type=float, default=24.0, help="run: solo turns longer than this are split (s)")
    ap.add_argument("--ab_min", type=float, default=0.15, help="run: lowest share of chorus (0-1)")
    ap.add_argument("--ab_max", type=float, default=0.40, help="run: highest share of chorus (0-1)")
    ap.add_argument("--no_time", action="store_true", help="eval: throw the timing away")
    a = ap.parse_args()
    if a.cmd == "run" and not a.input:
        ap.error("run needs an input file")
    {"train": cmd_train, "eval": cmd_eval, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
