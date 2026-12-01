"""Reference outputs of duet/arrange.py for scripts/check.mjs. Run inside the training project
(it needs the private training data):  python scripts/dump_reference.py reference.json
The output contains lyrics, so keep it local (reference*.json is git-ignored)."""
import json
import pickle
import sys

import numpy as np

from duet import arrange as A

b = pickle.loads(A.MODEL.read_bytes())
A.CHARS_PER_S.update(b["chars_per_s"])
m = b["model"]
out = []
for r in A.load_jsonl(A.TRAIN / "audio_gold.jsonl"):
    for no_time in (False, True):
        s = A.record_song(r, no_time=no_time)
        X = A.features(s)
        p = m.predict_proba(X)[:, 1]
        res = A.arrange(s, p)
        out.append({"texts": s["texts"], "times": s["times"], "sections": s["sections"] if not no_time else None,
                    "lang": s["lang"], "X": X.tolist(), "p": p.tolist(), "labels": res.labels, "method": res.method,
                    "balance": res.stats["balance"]})
json.dump({"chars_per_s": b["chars_per_s"], "songs": out}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), "songs")
