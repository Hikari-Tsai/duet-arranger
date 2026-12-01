"""Convert the chorus model (data/models/arrange_chorus.pkl, from `python -m duet.arrange train`)
to ONNX and check it gives the same probabilities.

  python scripts/export_onnx.py <arrange_chorus.pkl> <out_dir>
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnx.helper
from skl2onnx import to_onnx

# skl2onnx 1.20 + scikit-learn 1.9 pass numpy bools in some tree attributes; onnx wants ints.
_make_attribute = onnx.helper.make_attribute


def _attr(key, value, *a, **k):
    if isinstance(value, (list, tuple, np.ndarray)) and any(isinstance(v, (bool, np.bool_)) for v in value):
        value = [int(v) for v in value]
    return _make_attribute(key, value, *a, **k)


onnx.helper.make_attribute = _attr

src, out = Path(sys.argv[1]), Path(sys.argv[2])
b = pickle.loads(src.read_bytes())
m, feats = b["model"], b["feats"]
m.classes_ = np.array([0, 1])  # trained on bool labels; ONNX wants ints
X = np.random.default_rng(0).random((2000, len(feats)), dtype=np.float32) * 4 - 1
onx = to_onnx(m, X[:1], options={id(m): {"zipmap": False}}, target_opset=15)
out.mkdir(parents=True, exist_ok=True)
(out / "chorus.onnx").write_bytes(onx.SerializeToString())
sess = ort.InferenceSession(str(out / "chorus.onnx"))
names = [o.name for o in sess.get_outputs()]
p = sess.run(None, {sess.get_inputs()[0].name: X})[names.index("probabilities")][:, 1]
diff = float(np.abs(p - m.predict_proba(X)[:, 1]).max())
print("outputs", names, "max |onnx - sklearn| =", diff)
assert diff < 1e-4
cfg = {"features": feats, "chars_per_s": b["chars_per_s"], "cv": b["cv"],
       "input": sess.get_inputs()[0].name, "output": "probabilities"}
(out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(json.dumps(cfg, indent=1))
