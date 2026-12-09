"""
Scatter, box plot, and bar chart of Mean Pupil Diameter — REVERSE SECTION — TP1-TP10.
Uses merged CSVs, START_REVERSE/END_REVERSE markers, ET_PupilDiameter column.
Filtered: <1 mm and >8 mm removed.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
COL = "ET_PupilDiameter"

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)]
GROUPS = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
GROUP_COLORS  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
GROUP_MARKERS = ["o", "o", "s", "s"]

COMPARISON_PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3)]


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down correction. Returns adjusted p-values (same order as input)."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    if n == 0:
        return p_values
    order = np.argsort(p_values)
    adj = np.zeros(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj_p = min(float(p_values[idx]) * (n - rank), 1.0)
        running_max = max(running_max, adj_p)
        adj[idx] = running_max
    return adj


def extract_reverse_section(df):
    ec = "EventMarker"
    if ec not in df.columns:
        return None
    s = df[df[ec] == "START_REVERSE"]
    e = df[df[ec] == "END_REVERSE"]
    if len(s) == 0 or len(e) == 0:
        return None
    return df.loc[s.index[0]:e.index[0]].copy()


def sig_label(p):
    if p < 0.001:   return "***"
    elif p < 0.01:  return "**"
    elif p < 0.05:  return "*"
    return None


def draw_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0, zorder=6)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom",
            fontsize=7, fontweight="bold", zorder=6)


# ── Discover & load ──────────────────────────────────────────��──────
pattern = os.path.join(MERGED_DIR, "TP*_*_drive*.csv")
drives = []
for f in sorted(glob.glob(pattern)):
    fname = os.path.basename(f)
    parts = fname.replace(".csv", "").split("_")
    tp = parts[0]
    if tp not in TPS_TO_INCLUDE:
        continue
    condition = parts[1]
    drive_num = parts[2].replace("drive", "")
    drives.append({"tp": tp, "condition": condition, "drive": drive_num, "path": f,
                    "name": f"{tp} {condition} D{drive_num}"})

print(f"Found {len(drives)} merged CSV files")

# ── Compute mean pupil per reverse section ──────────────────────────
pupil_by_tp    = {g: {} for g in GROUPS}
pupil_arrays   = {g: [] for g in GROUPS}
valid_pct_arr  = {g: [] for g in GROUPS}
tp_labels      = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=["Timestamp", COL, "EventMarker"])
    rev = extract_reverse_section(df)
    if rev is None or len(rev) < 10:
        print(f"  {d['name']}: no reverse section")
        continue

    raw = pd.to_numeric(rev[COL], errors="coerce").dropna()
    if len(raw) == 0:
        continue
    if raw.median() < 0.1:
        raw = raw * 1000.0
    n_total = len(raw)
    vals = raw[(raw >= 1.0) & (raw <= 8.0)]
    if len(vals) == 0:
        continue
    pct_valid = len(vals) / n_total * 100
    mean_pupil = vals.mean()

    g = f"{d['condition']} D{d['drive']}"
    tp = d["tp"]
    pupil_by_tp[g][tp] = mean_pupil
    pupil_arrays[g].append(mean_pupil)
    valid_pct_arr[g].append(pct_valid)
    tp_labels[g].append(tp.replace("TP", ""))
    print(f"  {d['name']}: mean={mean_pupil:.2f} mm (valid={pct_valid:.1f}%)")

OUT_DIR = os.path.join(BASE_DIR, "All TPs")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# 1. SCATTER
# ══════════════════════════════════════════════════════════════════════
print("\n=== Scatter Plot ===")
fig, ax = plt.subplots(figsize=(10, 8))
for gi, g in enumerate(GROUPS):
    if not pupil_arrays[g]:
        continue
    n_tp = len(tp_labels[g])
    np.random.seed(42 + gi)
    x_jittered = gi + np.random.uniform(-0.15, 0.15, n_tp)
    ax.scatter(x_jittered, pupil_arrays[g], color=GROUP_COLORS[gi],
               marker=GROUP_MARKERS[gi], s=60, alpha=0.7,
               edgecolors="white", linewidth=0.5, zorder=3)
    for xi, yi, tp_num in zip(x_jittered, pupil_arrays[g], tp_labels[g]):
        ax.annotate(tp_num, (xi, yi), fontsize=7, fontweight="bold",
                    color=GROUP_COLORS[gi], ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points", zorder=4)
    ax.scatter(gi, np.mean(pupil_arrays[g]), color=GROUP_COLORS[gi],
               marker="D", s=120, edgecolors="black", linewidth=1.2, zorder=5)
    ax.scatter([], [], color=GROUP_COLORS[gi], marker=GROUP_MARKERS[gi],
               s=60, edgecolors="white", label=f"{g} (n={n_tp})")

ax.scatter([], [], color="gray", marker="D", s=120, edgecolors="black",
           linewidth=1.2, label="Mean")
ax.set_xticks(range(len(GROUPS)))
ax.set_xticklabels(GROUPS, fontsize=11)
ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

fig.suptitle(
    "REVERSE SECTION \u2014 Pupil Diameter (ET_PupilDiameter) \u2014 TP1-TP10\n"
    "Filtered: <1 mm and >8 mm removed",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "Pupil_scatter_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 2. BOX PLOT
# ══════════════════════════════════════════════════════════════════════
print("\n=== Box Plot (with Wilcoxon p-values) ===")
fig, ax = plt.subplots(figsize=(10, 8))
bp_data = [pupil_arrays[g] for g in GROUPS]
bp = ax.boxplot(bp_data, patch_artist=True, widths=0.6, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="black", markeredgecolor="black", markersize=6))
for patch, color in zip(bp["boxes"], GROUP_COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.6)
ax.set_xticklabels(GROUPS, fontsize=11)
ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

# ── Wilcoxon significance brackets ──
brackets = []
for gi_a, gi_b in COMPARISON_PAIRS:
    tp_a = pupil_by_tp[GROUPS[gi_a]]
    tp_b = pupil_by_tp[GROUPS[gi_b]]
    common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
    if len(common) < 3:
        continue
    va = [tp_a[t] for t in common]
    vb = [tp_b[t] for t in common]
    try:
        _, p_val = stats.wilcoxon(va, vb)
    except ValueError:
        continue
    label_sig = sig_label(p_val)
    x1 = gi_a + 1  # boxplot positions are 1-based
    x2 = gi_b + 1
    if label_sig:
        brackets.append((abs(gi_b - gi_a), x1, x2, label_sig, p_val))
    else:
        brackets.append((abs(gi_b - gi_a), x1, x2, f"p={p_val:.2f}", p_val))

brackets.sort(key=lambda b: (b[0], b[4]))
cluster_max = max((max(v) if v else 0 for v in bp_data), default=0)
step = cluster_max * 0.06 if cluster_max > 0 else 0.5
h = cluster_max * 0.015 if cluster_max > 0 else 0.1
y_base = cluster_max + step * 0.6
for bi, (span, x1, x2, label_txt, p_val) in enumerate(brackets):
    y = y_base + bi * step
    col = "black" if sig_label(p_val) else "gray"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=col,
            linewidth=0.8, zorder=6)
    ax.text((x1 + x2) / 2, y + h, label_txt, ha="center", va="bottom",
            fontsize=8, fontweight="bold" if sig_label(p_val) else "normal",
            color=col, zorder=6)

ylim = ax.get_ylim()
ax.set_ylim(ylim[0], ylim[1] * 1.15)

fig.suptitle(
    "REVERSE SECTION \u2014 Pupil Diameter (Box Plot) \u2014 TP1-TP10\n"
    "Wilcoxon signed-rank test",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "Pupil_boxplot_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 3. BAR CHARTS (t-test + Wilcoxon)
# ══════════════════════════════════════════════════════════════════════
test_configs = [
    ("Paired t-test",             "ttest",    "Pupil_barchart_ttest_reverse.png"),
    ("Wilcoxon signed-rank test", "wilcoxon", "Pupil_barchart_wilcoxon_reverse.png"),
]

for test_name, test_type, out_fname in test_configs:
    print(f"\n=== Bar Chart: {test_name} ===")
    fig, ax = plt.subplots(figsize=(10, 8))
    bar_width = 0.6
    bar_tops = {}

    # ── Phase 1: collect all t-test p-values for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _raw_ps, _keys = [], []
        for _gi_a, _gi_b in COMPARISON_PAIRS:
            _tp_a = pupil_by_tp[GROUPS[_gi_a]]
            _tp_b = pupil_by_tp[GROUPS[_gi_b]]
            _common = sorted(set(_tp_a.keys()) & set(_tp_b.keys()))
            if len(_common) < 3:
                continue
            _va = [_tp_a[t] for t in _common]
            _vb = [_tp_b[t] for t in _common]
            _, _p = stats.ttest_rel(_va, _vb)
            _raw_ps.append(_p)
            _keys.append((0, 0, _gi_a, _gi_b))
        if _raw_ps:
            _adjs = holm_bonferroni(np.array(_raw_ps))
            adj_map = {k: float(a) for k, a in zip(_keys, _adjs)}

    for gi, g in enumerate(GROUPS):
        vals = pupil_arrays[g]
        if not vals:
            continue
        mean_val = np.mean(vals)
        sem_val = stats.sem(vals) if len(vals) > 1 else 0
        ax.bar(gi, mean_val, width=bar_width, color=GROUP_COLORS[gi],
               alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
        ax.errorbar(gi, mean_val, yerr=sem_val, color="black",
                    capsize=5, capthick=1.2, linewidth=1.2, zorder=4, fmt="none")
        bar_tops[gi] = mean_val + sem_val

    # Significance brackets (TP-paired)
    brackets = []
    for gi_a, gi_b in COMPARISON_PAIRS:
        tp_a = pupil_by_tp[GROUPS[gi_a]]
        tp_b = pupil_by_tp[GROUPS[gi_b]]
        common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
        if len(common) < 3:
            continue
        va = [tp_a[t] for t in common]
        vb = [tp_b[t] for t in common]
        if test_type == "ttest":
            _, p_val = stats.ttest_rel(va, vb)
        else:
            try:
                _, p_val = stats.wilcoxon(va, vb)
            except ValueError:
                continue
        label = sig_label(p_val)
        n_p = len(common)
        if label:
            p_adj = adj_map.get((0, 0, gi_a, gi_b))
            disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
            brackets.append((abs(gi_b - gi_a), gi_a, gi_b, disp, p_val))
            print(f"  {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} {label} (n={n_p})")
        else:
            print(f"  {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} n.s. (n={n_p})")

    brackets.sort(key=lambda b: (b[0], b[4]))
    if bar_tops:
        cluster_max = max(bar_tops.values())
        step = cluster_max * 0.05; h = cluster_max * 0.012
        y_base = cluster_max + step * 0.8
        for bi, (span, gi_a, gi_b, label, p_val) in enumerate(brackets):
            draw_sig_bracket(ax, gi_a, gi_b, y_base + bi * step, h, label)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[gi], alpha=0.75,
               edgecolor="white", label=f"{g} (n={len(pupil_arrays[g])})")
               for gi, g in enumerate(GROUPS)]
    ax.legend(handles=handles, fontsize=9, loc="upper right")
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS, fontsize=11)
    ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
    ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    ylim = ax.get_ylim(); ax.set_ylim(ylim[0], ylim[1] * 1.12)

    suptitle_suffix = "\nHolm-Bonferroni corrected (adj)" if test_type == "ttest" else ""
    fig.suptitle(
        f"REVERSE SECTION \u2014 Pupil Diameter \u2014 TP1-TP10  |  Mean \u00b1 SEM\n"
        f"Filtered: <1 mm and >8 mm removed  |  "
        f"{test_name}: * p<0.05  ** p<0.01  *** p<0.001{suptitle_suffix}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, out_fname)
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out}")

print("\nDone!")
