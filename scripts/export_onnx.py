"""Convert the chorus and switch models (data/models/arrange_chorus.pkl, from
`python -m duet.arrange train`) to ONNX and check they give the same probabilities.

  python scripts/export_onnx.py <arrange_chorus.pkl> <out_dir> [real_rows.npz]

real_rows.npz (optional): arrays `chorus` and `switch` of real feature rows to check on as well.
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


def export(m, n_feats, path, real=None, nan_share=0.0):
    m.classes_ = np.array([0, 1])  # trained on bool labels; ONNX wants ints
    rng = np.random.default_rng(0)
    X = rng.random((3000, n_feats), dtype=np.float32) * 4 - 1
    if nan_share:  # missing values (no timing) must take the same branch as in scikit-learn
        X[rng.random(X.shape) < nan_share] = np.nan
    if real is not None:
        X = np.vstack([X, real.astype(np.float32)])
    onx = to_onnx(m, X[:1], options={id(m): {"zipmap": False}}, target_opset=15)
    path.write_bytes(onx.SerializeToString())
    sess = ort.InferenceSession(str(path))
    names = [o.name for o in sess.get_outputs()]
    p = sess.run(None, {sess.get_inputs()[0].name: X})[names.index("probabilities")][:, 1]
    diff = float(np.abs(p - m.predict_proba(X)[:, 1]).max())
    print(path.name, "rows", len(X), "max |onnx - sklearn| =", diff)
    assert diff < 1e-4
    return sess.get_inputs()[0].name


src, out = Path(sys.argv[1]), Path(sys.argv[2])
real = np.load(sys.argv[3]) if len(sys.argv) > 3 else {}
b = pickle.loads(src.read_bytes())
out.mkdir(parents=True, exist_ok=True)
cfg = {"features": b["feats"], "chars_per_s": b["chars_per_s"], "cv": b["cv"], "output": "probabilities",
       "input": export(b["model"], len(b["feats"]), out / "chorus.onnx", real.get("chorus"))}
if b.get("switch_model") is not None:
    cfg.update({"switch_features": b["switch_feats"], "switch_base_rate": b["switch_base_rate"],
                "switch_input": export(b["switch_model"], len(b["switch_feats"]), out / "switch.onnx",
                                       real.get("switch"), nan_share=0.1)})
    if b.get("switch_cv"):
        cfg["switch_cv"] = {m: {k: v[k] for k in ("learned_S", "rules") if k in v}
                            for m, v in b["switch_cv"].items() if isinstance(v, dict) and "rules" in v}
(out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in cfg.items() if "features" not in k}, indent=1))
