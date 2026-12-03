"""Draw the figures of EXPERIMENTS.md from the aggregate JSON files in results/.

  python scripts/plot_results.py          # -> figures/*.png
needs: matplotlib, a Traditional Chinese font (Microsoft JhengHei, Noto Sans TC or PingFang TC)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
J = lambda n: json.loads((RES / n).read_text(encoding="utf-8"))

# ---- style: reference palette (light), validated: slots 1-3 pass all-pairs CVD / normal-vision checks
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#3987e5", "#184f95"]          # ordinal blue steps (versions v0 -> v2)
GRAY, GRAY_L = "#898781", "#c3c2b7"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
fonts = {f.name for f in font_manager.fontManager.ttflist}
CJK = next((f for f in ("Microsoft JhengHei", "Noto Sans TC", "Noto Sans CJK TC", "PingFang TC") if f in fonts), None)
plt.rcParams.update({
    "font.family": [CJK or "sans-serif", "Segoe UI", "DejaVu Sans"], "font.size": 10.5, "axes.unicode_minus": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRAY_L, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("->", FIG / name)


def note(ax, text, y=-0.2):
    ax.text(0, y, text, transform=ax.transAxes, fontsize=9, color=GRAY, va="top")


pct = lambda v: f"{v * 100:.1f}%"

# ------------------------------------------------------------------ 1. audio pipeline
d = J("audio_pipeline.json")
names = [("perm_acc", "逐行正確率\n（允許 A/B 對調）"), ("f1_AB", "合唱 F1"), ("switch_f1", "換人點 F1")]
vers = [("v0", "auto-v0 聲紋分群"), ("v1", "auto-v1 ＋音訊合唱分類器"), ("v2", "auto-v2 ＋LLM 修正")]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
w = 0.26
for j, (v, lab) in enumerate(vers):
    xs = [i + (j - 1) * (w + 0.02) for i in range(len(names))]
    vals = [d[v][k] for k, _ in names]
    ax.bar(xs, vals, w, color=RAMP[j], label=lab, zorder=2)
    if v == "v2":
        for x, y in zip(xs, vals):
            ax.text(x, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(range(len(names)), [n for _, n in names])
ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False)
ax.set_title("音訊流程的自動標註（22 首人工核對歌）")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
save(fig, "audio_pipeline.png")

# ------------------------------------------------------------------ 2. active learning trade-off
a = J("active_learning.json")
t = sorted([r for r in a["table"] if r["hidden"] >= 0.01] + [{"hidden": 0.20, "acc_hidden": 0.921}], key=lambda r: r["hidden"])
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot([r["hidden"] for r in t], [r["acc_hidden"] for r in t], color=BLUE, marker="o", ms=5, zorder=3)
ax.axhline(a["prefill_acc"], color=GRAY, lw=1, ls="--")
ax.text(0.99, a["prefill_acc"] - 0.006, f"全部預填的正確率 {pct(a['prefill_acc'])}", color=INK2, fontsize=9, ha="right", va="top")
ax.scatter([0.20], [0.921], s=90, facecolor="none", edgecolor=INK, lw=1.4, zorder=4)
ax.annotate("採用：藏 20%，正確率 92.1%", (0.20, 0.921), xytext=(0.34, 0.945), fontsize=9.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
ax.set_xlabel("隱藏的行比例")
ax.set_ylabel("被隱藏的行的正確率")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("主動學習：隱藏越少，藏起來的越可靠")
save(fig, "active_learning.png")

# ------------------------------------------------------------------ 3. lyrics-only models: AUC with 95% CI
rows = J("lyrics_models.json")["rows"]
ARM = {"H": "H 人工", "S": "S 自動", "B": "B 混合", "A": "A 自動＋文字"}
MOD = {"feature_crf": ("CRF", BLUE), "song_tagger": ("Transformer", ORANGE)}
FEA = {"lyrics": "歌詞", "lyrics+time": "歌詞＋時間"}
order = [(arm, f, m) for arm in "HSBA" for m in MOD for f in FEA]
get = {(r["arm"], r["features"], r["model"]): r for r in rows}
order = [k for k in order if k in get]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.2), sharey=True)
for ax, (key, title, ref) in zip(axes, [("auc_ab", "合唱 AUC", 0.857), ("auc_switch", "換人 AUC", None)]):
    for i, k in enumerate(order):
        r = get[k]
        lab, col = MOD[k[2]]
        y = len(order) - 1 - i
        lo, hi = r[key + "_ci"]
        ax.plot([lo, hi], [y, y], color=col, lw=2, alpha=0.55, solid_capstyle="round")
        ax.scatter(r[key], y, s=36, color=col if k[1] == "lyrics+time" else SURF, edgecolor=col, lw=1.6, zorder=3)
    ax.axvline(0.5, color=GRAY, lw=1, ls=":")
    ax.text(0.5, len(order) - 0.35, "亂猜 0.5", color=GRAY, fontsize=8.5, ha="center", va="bottom")
    if ref:
        ax.axvline(ref, color=GRAY, lw=1, ls="--")
        ax.text(ref, len(order) - 0.35, f"音訊 auto-v1 {ref}", color=GRAY, fontsize=8.5, ha="center", va="bottom")
    ax.set_xlim(0.35, 0.92)
    ax.set_ylim(-0.6, len(order) + 0.4)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    for g in range(1, 4):
        ax.axhline(len(order) - 0.5 - 4 * g, color=GRID, lw=1)
axes[0].set_yticks(range(len(order)), [f"{ARM[a]}  {FEA[f]}  {MOD[m][0]}" for a, f, m in order][::-1])
from matplotlib.lines import Line2D
h = [Line2D([], [], color=BLUE, marker="o", lw=2, label="CRF"), Line2D([], [], color=ORANGE, marker="o", lw=2, label="Transformer"),
     Line2D([], [], color=INK2, marker="o", lw=0, markerfacecolor=INK2, label="實心：歌詞＋時間"),
     Line2D([], [], color=INK2, marker="o", lw=0, markerfacecolor=SURF, label="空心：只有歌詞")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.03), fontsize=9)
fig.suptitle("只看歌詞判斷誰唱：AUC 與 95% 信賴區間（5 折，22 首）", x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
fig.subplots_adjust(bottom=0.11, wspace=0.08)
save(fig, "lyrics_models.png")

# ------------------------------------------------------------------ 4-6. ROC / PR / calibration (out-of-fold)
cv = J("curves.json")


def roc_panel(ax, series, title):
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls=":")
    for name, (lab, col, ls) in series.items():
        c = cv_part[name]
        ax.plot(c["roc"]["fpr"], c["roc"]["tpr"], color=col, ls=ls, lw=2 if ls == "-" else 1.6,
                label=f"{lab}  AUC {c['auc']:.3f}")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("偽陽性率（FPR）"), ax.set_ylabel("真陽性率（TPR）")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8.8, handlelength=1.8)


def pr_panel(ax, series, title):
    for name, (lab, col, ls) in series.items():
        c = cv_part[name]
        ax.plot(c["pr"]["recall"], c["pr"]["precision"], color=col, ls=ls, lw=2 if ls == "-" else 1.6,
                label=f"{lab}  AP {c['ap']:.3f}")
    base = next(iter(cv_part.values()))["pos_rate"]
    ax.axhline(base, color=GRAY, lw=1, ls=":")
    ax.text(0.01, base - 0.015, f"基準（正例比例）{base:.2f}", color=GRAY, fontsize=8.5, ha="left", va="top")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
    ax.set_xlabel("召回率（Recall）"), ax.set_ylabel("精確率（Precision）")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8.8, handlelength=1.8)


cv_part = {**cv["chorus"]["time"], **{k + "_nt": v for k, v in cv["chorus"]["lyrics_only"].items()}}
ser = {"chorus_model": ("合唱模型（歌詞＋時間）", BLUE, "-"), "chorus_model_nt": ("合唱模型（只有歌詞）", ORANGE, "-"),
       "crf_S_time": ("第 4 節 CRF（歌詞＋時間）", GRAY, "--")}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
roc_panel(axes[0], ser, "合唱模型 ROC")
pr_panel(axes[1], ser, "合唱模型 Precision–Recall")
note(axes[0], f"22 首核對歌的 {cv['chorus']['time']['chorus_model']['n']:,} 行，5 折，測試歌不在訓練資料中。", -0.2)
save(fig, "chorus_roc_pr.png")

cv_part = {**cv["switch"]["time"], **{k + "_nt": v for k, v in cv["switch"]["lyrics_only"].items()}}
ser_t = {"learned_S": ("換人模型（自動標註）", BLUE, "-"), "learned_H": ("換人模型（人工標註 17 首）", ORANGE, "-"),
         "crf_S_time": ("第 4 節 CRF", AQUA, "-"), "rules": ("固定規則", GRAY, "--")}
ser_l = {"learned_S_nt": ("換人模型（自動標註）", BLUE, "-"), "learned_H_nt": ("換人模型（人工標註 17 首）", ORANGE, "-"),
         "crf_S_lyrics_nt": ("第 4 節 CRF", AQUA, "-"), "rules_nt": ("固定規則（常數）", GRAY, "--")}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
roc_panel(axes[0], ser_t, "換人 ROC：歌詞＋時間軸")
roc_panel(axes[1], ser_l, "換人 ROC：只有歌詞")
note(axes[0], f"22 首核對歌的 {cv['switch']['time']['learned_S']['n']:,} 個交界（{pct(cv['switch']['time']['learned_S']['pos_rate'])} 換人），5 折。", -0.2)
save(fig, "switch_roc.png")

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
for ax, (part, name, title, col) in zip(axes, [("chorus", "chorus_model", "合唱模型", BLUE), ("switch", "learned_S", "換人模型", BLUE)]):
    c = cv[part]["time"][name]["calibration"]
    hi = max(max(b["pred"] for b in c), max(b["obs"] for b in c)) * 1.1
    ax.plot([0, hi], [0, hi], color=GRAY, lw=1, ls=":")
    ax.plot([b["pred"] for b in c], [b["obs"] for b in c], color=col, marker="o", ms=5)
    ax.set_xlim(0, hi), ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("預測機率（每組 10% 的資料）"), ax.set_ylabel("實際比例")
    ax.set_title(f"{title}校準（歌詞＋時間）")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
note(axes[0], "點在虛線上代表機率準確；高於虛線代表低估。", -0.2)
save(fig, "calibration.png")

# ------------------------------------------------------------------ 7. switch AUC with CI (both inputs)
sw = J("switch.json")["switch_model_cv"]
meth = [("learned_S", "換人模型（自動標註）"), ("learned_H", "換人模型（人工標註）"), ("chorus_delta", "合唱機率的變化量"),
        ("crf_S", "第 4 節 CRF"), ("rules", "固定規則")]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for j, (mode, lab, col, dy) in enumerate([("time", "歌詞＋時間軸", BLUE, 0.15), ("lyrics_only", "只有歌詞", ORANGE, -0.15)]):
    for i, (k, _) in enumerate(meth):
        kk = k if k != "crf_S" else ("crf_S_time" if mode == "time" else "crf_S_lyrics")
        v = sw[mode][kk]
        y = len(meth) - 1 - i + dy
        ax.plot(v["ci"], [y, y], color=col, lw=2, alpha=0.55)
        ax.scatter(v["auc"], y, s=36, color=col, zorder=3, label=lab if i == 0 else None)
        ax.text(v["ci"][1] + 0.006, y, f"{v['auc']:.3f}", va="center", fontsize=8.5, color=INK2)
ax.axvline(0.5, color=GRAY, lw=1, ls=":")
ax.set_yticks(range(len(meth)), [m for _, m in meth][::-1])
ax.grid(axis="y", visible=False)
ax.set_xlim(0.45, 0.8)
ax.set_xlabel("換人 AUC（95% 信賴區間，2,000 次 bootstrap）")
ax.set_title("換人模型與其他方法")
ax.legend(loc="lower right", fontsize=9)
save(fig, "switch_auc.png")

# ------------------------------------------------------------------ 8. feature importance
ci = cv["chorus_feature_importance_(in_sample)"][:10]
si = J("switch.json")["switch_model_cv"]["top_features_on_gold_(in_sample)"][:10]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (rows_, title) in zip(axes, [(ci, "合唱模型"), (si, "換人模型")]):
    labs = [r[0] for r in rows_][::-1]
    vals = [r[1] for r in rows_][::-1]
    ax.barh(range(len(vals)), vals, 0.62, color=BLUE, zorder=2)
    ax.set_yticks(range(len(vals)), labs, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("打亂後 AUC 下降")
    ax.set_title(f"{title}：前 10 個特徵")
note(axes[0], "排列重要度：在 22 首核對歌上打亂單一特徵（模型用全部訓練資料，屬樣本內）。", -0.18)
fig.subplots_adjust(wspace=0.45)
save(fig, "feature_importance.png")

# ------------------------------------------------------------------ 9. real duets vs the arranger
dd = J("data.json")
grid = J("switch.json")["arranger_grid_22_songs"]
cur = grid["time|w=1.0 pause=1.5 tight=2.5 cons=0.5"]
items = [("balance_gap_seconds", "兩人演唱秒數差", cur["balance"]), ("chorus_share_of_seconds", "合唱占演唱秒數", cur["ab_share"]),
         ("turn_length_seconds", "每次輪唱秒數", None)]
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9))
for ax, (k, title, arr) in zip(axes, items):
    for j, (src, lab, col) in enumerate([("real_duets_hand_checked", "原唱（22 首核對）", BLUE), ("real_duets_auto_labels", "原唱（350 首自動標註）", ORANGE)]):
        q = dd[src][k]
        y = 1 - j
        ax.plot([q["p10"], q["p90"]], [y, y], color=col, lw=2, alpha=0.4)
        ax.plot([q["p25"], q["p75"]], [y, y], color=col, lw=7, alpha=0.75, solid_capstyle="butt")
        ax.scatter(q["median"], y, s=40, color=SURF, edgecolor=col, lw=2, zorder=3)
    if arr is not None:
        ax.axvline(arr, color=INK, lw=1.4)
        ax.text(arr, 1.55, f"分配器 {arr:.1%}", fontsize=9, color=INK, ha="left")
    ax.set_yticks([1, 0], ["22 首核對", "350 首自動"] if ax is axes[0] else ["", ""])
    ax.set_ylim(-0.6, 1.8)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=11)
    if k != "turn_length_seconds":
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    else:
        ax.set_xlabel("秒")
note(axes[0], "細線：10%–90%；粗線：25%–75%；圓點：中位數。分配器是現行版本在 22 首核對歌的平均。", -0.32)
fig.suptitle("真實對唱怎麼分配", x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK, y=1.09)
save(fig, "real_duets.png")

# ------------------------------------------------------------------ 10. arranger vs original vs template vs old rules
ev = J("arranger.json")["evaluation"]["with_timing"]
old = grid["time|w=0.0 pause=0.6 tight=0.8 cons=0.0"]
srcs = [("現行分配器", cur, BLUE), ("舊規則分配器", old, ORANGE), ("原唱分配", ev["original"], GRAY), ("簡單模板", ev["template"], GRAY_L)]
mets = [("balance", "兩人秒數差", "低較好"), ("half_balance", "前／後半首最大差", "低較好"),
        ("switch_pause", "換人處有 ≥1 秒停頓", "高較好"), ("switch_tight", "換人處緊接著唱", "低較好")]
fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.3), sharey=True)
for ax, (k, title, hint) in zip(axes, mets):
    vals = [s[1][k] for s in srcs]
    ax.barh(range(len(srcs))[::-1], vals, 0.62, color=[s[2] for s in srcs], zorder=2)
    for y, v in zip(range(len(srcs))[::-1], vals):
        ax.text(v + 0.01, y, f"{v:.1%}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, max(vals) * 1.35)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{title}\n", fontsize=10.5)
    ax.text(0, 1.04, hint, transform=ax.transAxes, fontsize=8.5, color=GRAY)
axes[0].set_yticks(range(len(srcs))[::-1], [s[0] for s in srcs])
note(axes[0], "22 首核對歌、有時間軸、5 折（模型沒看過測試歌）。違反檢查的歌：現行 0/22、舊規則 0/22、原唱 22/22、模板 20/22。", -0.2)
fig.suptitle("分配器和原唱、模板比較", x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK, y=1.11)
save(fig, "arranger_compare.png")

# ------------------------------------------------------------------ 11. parameter sweep
fig, ax = plt.subplots(figsize=(6.6, 4.2))
pts = [(k, v) for k, v in grid.items() if k.startswith("time|")]
for k, v in pts:
    chosen = k == "time|w=1.0 pause=1.5 tight=2.5 cons=0.5"
    base = k == "time|w=0.0 pause=0.6 tight=0.8 cons=0.0"
    cons = float(k.split("cons=")[1])
    col = BLUE if cons > 0 else ORANGE
    ax.scatter(v["switch_pause"], v["repeat_consistency"], s=110 if chosen else 40, color=col,
               edgecolor=INK if chosen else SURF, lw=1.6 if chosen else 1, zorder=3 if chosen else 2)
    if chosen:
        ax.annotate("選定", (v["switch_pause"], v["repeat_consistency"]), xytext=(8, 8), textcoords="offset points", fontsize=9.5, color=INK)
    if base:
        ax.annotate("舊規則", (v["switch_pause"], v["repeat_consistency"]), xytext=(8, -12), textcoords="offset points", fontsize=9.5, color=INK)
ax.axhline(grid[pts[0][0]]["real_consistency"], color=GRAY, lw=1, ls="--")
ax.text(0.73, grid[pts[0][0]]["real_consistency"] + 0.008, "原唱 61%", color=GRAY, fontsize=9, ha="right")
ax.set_xlabel("換人處有 ≥1 秒停頓")
ax.set_ylabel("重複段落分配一致")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
h = [Line2D([], [], color=ORANGE, marker="o", lw=0, label="沒有一致性懲罰"), Line2D([], [], color=BLUE, marker="o", lw=0, label="一致性權重 0.5 或 1.0")]
ax.legend(handles=h, loc="center left", fontsize=9)
ax.set_title("參數搜尋：16 組設定（22 首，有時間軸）")
note(ax, "每點是一組換人模型權重、停頓獎勵、緊接懲罰、一致性權重；全部 16 組都沒有違反檢查的歌。", -0.16)
save(fig, "sweep.png")

# ------------------------------------------------------------------ 12. stress test
st = J("stress.json")["settings"]
lab = {"default": "預設", "min_solo_10s": "最短獨唱 10 秒", "chorus_0_to_20pct": "合唱 0–20%",
       "max_solo_12s": "獨唱上限 12 秒", "chorus_30_to_60pct": "合唱 30–60%"}
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, (k, v) in enumerate(st.items()):
    y = len(st) - 1 - i
    b, a2 = v["before_auto_adjust"], v["after_auto_adjust"]
    ax.plot([a2, b], [y, y], color=GRAY_L, lw=2, zorder=1)
    ax.scatter(b, y, s=50, color=ORANGE, zorder=2, label="自動調整前" if i == 0 else None)
    ax.scatter(a2, y, s=50, color=BLUE, zorder=3, label="自動調整後" if i == 0 else None)
    ax.text(b + 0.4, y, str(b), va="center", fontsize=9, color=INK2)
    ax.text(a2 - 0.4, y, str(a2), va="center", ha="right", fontsize=9, color=INK)
ax.set_yticks(range(len(st)), [lab[k] for k in st][::-1])
ax.set_xlim(-1.5, 19)
ax.grid(axis="y", visible=False)
ax.set_xlabel("700 次中未通過檢查的次數")
ax.set_xticks(range(0, 19, 3))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
ax.set_title("壓力測試：350 首 ×（有時間軸、只有歌詞）")
save(fig, "stress.png")
