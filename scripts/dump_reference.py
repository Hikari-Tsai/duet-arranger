"""Reference outputs of duet/arrange.py for scripts/check.mjs. Run inside the training project
(it needs the private training data):  python scripts/dump_reference.py reference.json
The output contains lyrics, so keep it local (reference*.json is git-ignored)."""
import json
import pickle
import sys
from dataclasses import replace

import numpy as np

from duet import arrange as A

b = pickle.loads(A.MODEL.read_bytes())
A.CHARS_PER_S.update(b["chars_per_s"])
m, ms = b["model"], b.get("switch_model")
R = replace(A.Rules(), switch_base_rate=b.get("switch_base_rate", 0.25))


def nan_to_none(a):
    return [[None if v != v else float(v) for v in row] for row in a.tolist()]


out = []
for r in A.load_jsonl(A.TRAIN / "audio_gold.jsonl"):
    for no_time in (False, True):
        s = A.record_song(r, no_time=no_time)
        X = A.features(s)
        p = m.predict_proba(X)[:, 1]
        rec = {"texts": s["texts"], "times": s["times"], "sections": s["sections"] if not no_time else None,
               "lang": s["lang"], "X": X.tolist(), "p": p.tolist()}
        if ms is not None:
            Xs = A.boundary_features(s, X)
            s["p_sw"] = np.concatenate([[0.0], ms.predict_proba(Xs)[:, 1]])
            rec.update({"Xs": nan_to_none(Xs), "p_sw": s["p_sw"].tolist()})
        res = A.arrange(s, p, R)
        rec.update({"labels": res.labels, "method": res.method, "balance": res.stats["balance"],
                    "repeat_consistency": res.stats["repeat_consistency"]})
        out.append(rec)
json.dump({"chars_per_s": b["chars_per_s"], "switch_base_rate": R.switch_base_rate, "songs": out},
          open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), "songs")
