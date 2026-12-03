"""Out-of-fold curves for the public experiment report: ROC / PR / calibration of the chorus and
switch models on the 22 hand-checked songs (5 folds, test songs never in training).
Writes only pooled curve points, AUCs and feature importances: no song ids, titles or lyrics.

  PYTHONPATH=. python scripts/export_curves.py release/duet-arranger/results/curves.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from duet import arrange as A
from duet import switch_model as S

out = Path(sys.argv[1])
bundle = __import__("pickle").loads(A.MODEL.read_bytes())
A.CHARS_PER_S.update(bundle["chars_per_s"])
crf = S.crf_scores()
crf_ab = {}
for k in range(5):
    p = S.EXP / f"S{k}_t" / "test_preds.json"
    d = json.loads(p.read_text())
    for sid, ps in zip(d["gold"]["song_id"], d["feature_crf"]["p_ab"]):
        crf_ab[sid] = np.array(ps)

chorus = {"time": {}, "lyrics_only": {}}
switch = {"time": {}, "lyrics_only": {}}
add = lambda d, k, y, p: d.setdefault(k, ([], []))[0].append(y) or d[k][1].append(p)
for k in range(5):
    test = A.load_jsonl(A.TRAIN / f"folds/gold_{k}.jsonl")
    ex = {r["song_id"] for r in test}
    tr = A.training_songs(exclude=ex)
    m_c, m_s, m_h = A.fit(tr), S.fit(tr), S.fit(S.hand_songs(exclude=ex))
    for r in test:
        for mode, nt in (("time", False), ("lyrics_only", True)):
            s = A.record_song(r, no_time=nt)
            yab = np.array([l == "AB" for l in s["labels"]], dtype=int)
            pc = A.p_chorus(m_c, s)
            add(chorus[mode], "chorus_model", yab, pc)
            if mode == "time" and r["song_id"] in crf_ab:
                add(chorus[mode], "crf_S_time", yab, crf_ab[r["song_id"]])
            y = S.targets(s["labels"])
            add(switch[mode], "learned_S", y, S.p_switch(m_s, s)[1:])
            add(switch[mode], "learned_H", y, S.p_switch(m_h, s)[1:])
            add(switch[mode], "rules", y, -A.switch_costs(s, A.Rules())[1:])
            add(switch[mode], "chorus_delta", y, np.abs(np.diff(pc)))
            tag = "crf_S_time" if mode == "time" else "crf_S_lyrics"
            if r["song_id"] in crf.get(tag, {}):
                add(switch[mode], tag, y, crf[tag][r["song_id"]][1:])
    print(f"fold {k} done", flush=True)


def thin(xs, ys, n=120):
    """Keep about n points along the curve (plus both ends) so the JSON stays small."""
    idx = np.unique(np.r_[0, np.linspace(0, len(xs) - 1, n).round().astype(int), len(xs) - 1])
    return [round(float(v), 4) for v in xs[idx]], [round(float(v), 4) for v in ys[idx]]


def curves(groups):
    res = {}
    for name, (ys, ps) in groups.items():
        y, p = np.concatenate(ys), np.concatenate(ps)
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        f, t = thin(fpr, tpr)
        r_, p_ = thin(rec[::-1], prec[::-1])
        res[name] = {"auc": round(float(roc_auc_score(y, p)), 4), "ap": round(float(average_precision_score(y, p)), 4),
                     "n": int(len(y)), "pos_rate": round(float(y.mean()), 4),
                     "roc": {"fpr": f, "tpr": t}, "pr": {"recall": r_, "precision": p_}}
        if name in ("chorus_model", "learned_S", "learned_H"):   # probabilities: calibration
            edges = np.quantile(p, np.linspace(0, 1, 11))
            b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
            res[name]["calibration"] = [{"pred": round(float(p[b == i].mean()), 4), "obs": round(float(y[b == i].mean()), 4),
                                         "n": int((b == i).sum())} for i in range(10) if (b == i).any()]
    return res


result = {"description": "Out-of-fold predictions on the 22 hand-checked songs (5 folds), pooled over lines "
                         "(chorus) or line boundaries (switch). Curves thinned to about 120 points.",
          "chorus": {m: curves(g) for m, g in chorus.items()},
          "switch": {m: curves(g) for m, g in switch.items()}}

# chorus model feature importance (whole training set; permutation on the hand-checked songs, in sample)
m = A.fit(A.training_songs())
gs = [A.record_song(r) for r in A.load_jsonl(A.TRAIN / "audio_gold.jsonl")]
X = np.vstack([A.features(s) for s in gs])
y = np.concatenate([[l == "AB" for l in s["labels"]] for s in gs]).astype(int)
pi = permutation_importance(m, X, y, scoring="roc_auc", n_repeats=5, random_state=0)
order = np.argsort(-pi.importances_mean)
result["chorus_feature_importance_(in_sample)"] = [[A.FEATS[i], round(float(pi.importances_mean[i]), 4),
                                                     round(float(pi.importances_std[i]), 4)] for i in order]
out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
for part in ("chorus", "switch"):
    for mode, g in result[part].items():
        print(part, mode, {k: (v["auc"], v["ap"]) for k, v in g.items()})
print("->", out)
