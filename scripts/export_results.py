"""Collect the experiment results into aggregate JSON files for the public duet-arranger repo.
Only counts, means and metrics are written: no song ids, titles, lyrics or audio.

  PYTHONPATH=. python scripts/export_results.py release/duet-arranger/results
needs: data/train (duet.audio_dataset), data/arrange/eval*.json (duet.arrange eval),
runs/audio_exp/{summary,paired}.json (copied from the training server), data/models/arrange_chorus.pkl
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def _clean(o):
    """NaN (metrics that need timing, on lyrics-only runs) -> null, so the files are valid JSON."""
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def dump(name, obj):
    (out / name).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print("->", out / name)


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


# ---------------------------------------------------------------- data
gold = load_jsonl("data/train/audio_gold.jsonl")
auto = load_jsonl("data/train/audio_auto_all.jsonl")
junk = json.loads(Path("data/audio_labels/junk_lines.json").read_text(encoding="utf-8"))
n_raw = sum(1 for _ in open("data/audio_labels/auto_v0.jsonl", encoding="utf-8"))


def duet_stats(songs):
    ab, bal, runs, runs_s, sw_sec, sw_rate, gap_sw, gap_no = [], [], [], [], [], [], [], []
    for s in songs:
        L = s["lines"]
        lab = [l["label"] for l in L]
        t = [l["time"] for l in L]
        d = [max(0.1, e - b) for b, e in t]
        tot = sum(d)
        ab.append(sum(x for x, l in zip(d, lab) if l == "AB") / tot)
        a = sum(x for x, l in zip(d, lab) if l in ("A", "AB"))
        b = sum(x for x, l in zip(d, lab) if l in ("B", "AB"))
        bal.append(abs(a - b) / (a + b))
        r, rs = 1, d[0]
        for i in range(1, len(L)):
            g = t[i][0] - t[i - 1][1]
            if lab[i] != lab[i - 1]:
                runs.append(r); runs_s.append(rs); r, rs = 1, d[i]
                gap_sw.append(g); sw_sec.append(L[i]["section"] != L[i - 1]["section"])
            else:
                r += 1; rs += d[i]; gap_no.append(g)
        runs.append(r); runs_s.append(rs)
        sw_rate.append(sum(lab[i] != lab[i - 1] for i in range(1, len(L))) / len(L))

    def q(x):
        return dict(zip(["p10", "p25", "median", "p75", "p90"], np.round(np.percentile(x, [10, 25, 50, 75, 90]), 3).tolist()))
    return {"n_songs": len(songs), "chorus_share_of_seconds": q(ab), "balance_gap_seconds": q(bal),
            "turn_length_lines": q(runs), "share_of_one_line_turns": round(float(np.mean(np.array(runs) == 1)), 3),
            "turn_length_seconds": q(runs_s), "pause_before_switch_s": q(gap_sw), "pause_without_switch_s": q(gap_no),
            "switches_at_section_boundary": round(float(np.mean(sw_sec)), 3), "switches_per_line": q(sw_rate)}


dump("data.json", {
    "songs_collected": n_raw,
    "songs_dropped_as_not_lyrics": sum(1 for v in junk.values() if v.get("song")),
    "lines_dropped_as_not_lyrics_in_kept_songs": sum(len(v.get("lines", {})) for v in junk.values() if not v.get("song")),
    "songs_used": len(auto), "lines_used": sum(len(s["lines"]) for s in auto),
    "hand_checked": {"songs": len(gold), "lines": sum(len(s["lines"]) for s in gold)},
    "real_duets_hand_checked": duet_stats(gold), "real_duets_auto_labels": duet_stats(auto),
})

# ---------------------------------------------------------------- audio pipeline
dump("audio_pipeline.json", json.loads(Path("data/train/audio_pipeline_on_gold.json").read_text(encoding="utf-8")))
conf = json.loads(Path("data/audio_labels/confidence.json").read_text(encoding="utf-8"))
dump("active_learning.json", {"target_precision": conf["target"], "threshold": conf["threshold"], **conf["cv"]})

# ---------------------------------------------------------------- lyrics-only models
rows = []
for k, v in json.loads(Path("runs/audio_exp/summary.json").read_text(encoding="utf-8")).items():
    parts = k.split()
    rows.append({"arm": parts[0], "features": parts[-2], "model": parts[-1], **{m: v[m] for m in v}})
dump("lyrics_models.json", {"rows": rows, "paired": json.loads(Path("runs/audio_exp/paired.json").read_text(encoding="utf-8"))})

# ---------------------------------------------------------------- arranger
b = pickle.loads(Path("data/models/arrange_chorus.pkl").read_bytes())
ev = {}
for tag in ("", "_no_time"):
    rs = json.loads(Path(f"data/arrange/eval{tag}.json").read_text(encoding="utf-8"))
    keys = ["balance", "half_balance", "ab_share", "switch_per_min", "min_solo_s", "max_solo_s", "short_solo",
            "switch_at_section", "switch_tight", "switch_pause"]
    ev["with_timing" if not tag else "lyrics_only"] = {
        src: {**{k: round(float(np.nanmean([r[src].get(k, np.nan) for r in rs])), 4) for k in keys},
              "songs_failing_a_check": sum(bool(r[src]["problems"]) for r in rs)}
        for src in ("arranged", "original", "template")} | {
        "agreement_with_real_parts": {k: round(float(np.mean([r[k] for r in rs])), 4)
                                      for k in ("agree_perm_acc", "agree_switch_f1", "agree_f1_AB")},
        "n_songs": len(rs)}
dump("arranger.json", {"chorus_model_cv": b["cv"], "evaluation": ev})

# ---------------------------------------------------------------- switch model + consistency
sweep = json.loads(Path("data/arrange/switch_sweep.json").read_text(encoding="utf-8"))
dump("switch.json", {
    "switch_model_cv": json.loads(Path("data/arrange/switch_cv.json").read_text(encoding="utf-8")),
    "arranger_grid_22_songs": sweep,
    "chosen": {"switch_weight": 1.0, "pause_bonus": 1.5, "tight_cost": 2.5, "consistency_weight": 0.5},
    "stress_700_runs_default": {"old_rules": {"failing": 2, "switch_pause": 0.631, "switch_tight": 0.127, "repeat_consistency": 0.460},
                                "current": {"failing": 3, "switch_pause": 0.670, "switch_tight": 0.085, "repeat_consistency": 0.783}},
})
