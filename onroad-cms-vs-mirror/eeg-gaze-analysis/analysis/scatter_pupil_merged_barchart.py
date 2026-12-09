"""
Bar chart with SEM of Mean Pupil Diameter per condition — TP1-TP10.
Two versions: paired t-test and Wilcoxon signed-rank test.
Uses merged CSVs, ET_PupilDiameter column.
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

# Pairs to compare (index into GROUPS):
# 0=CMS D1, 1=Mirror D1, 2=CMS D2, 3=Mirror D2
COMPARISON_PAIRS = [
    (0, 1),  # CMS D1 vs Mirror D1
    (2, 3),  # CMS D2 vs Mirror D2
    (0, 2),  # CMS D1 vs CMS D2
    (1, 3),  # Mirror D1 vs Mirror D2
]


# ── Helpers ─────────────────────────────────────────────────────────
def sig_label(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return None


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


def draw_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black",
            linewidth=1.0, zorder=6)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom",
            fontsize=7, fontweight="bold", zorder=6)


# ── Discover & load merged CSVs ────────────────────────────────────
pattern = os.path.join(MERGED_DIR, "TP*_*_drive*.csv")
csv_files = sorted(glob.glob(pattern))

drives = []
for f in csv_files:
    fname = os.path.basename(f)
    parts = fname.replace(".csv", "").split("_")
    tp = parts[0]
    if tp not in TPS_TO_INCLUDE:
        continue
    condition = parts[1]
    drive_num = parts[2].replace("drive", "")
    drives.append({
        "tp": tp, "condition": condition,
        "drive": drive_num, "path": f,
        "name": f"{tp} {condition} D{drive_num}",
    })

print(f"Found {len(drives)} merged CSV files")

# ── Compute mean pupil diameter per drive ───────────────────────────
pupil_arrays     = {g: [] for g in GROUPS}
valid_pct_arrays = {g: [] for g in GROUPS}
tp_labels        = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=[COL])
    raw = pd.to_numeric(df[COL], errors="coerce").dropna()
    if raw.median() < 0.1:
        raw = raw * 1000.0
    n_total = len(raw)
    # Filter out blink/tracking-loss artifacts (<1mm) and implausible values (>8mm)
    vals = raw[(raw >= 1.0) & (raw <= 8.0)]
    pct_valid = len(vals) / n_total * 100
    mean_pupil = vals.mean()
    g = f"{d['condition']} D{d['drive']}"
    pupil_arrays[g].append(mean_pupil)
    valid_pct_arrays[g].append(pct_valid)
    tp_labels[g].append(d["tp"])
    print(f"  {d['name']}: mean pupil = {mean_pupil:.2f} mm  "
          f"(valid={pct_valid:.1f}%)")


# ── Generate bar charts (parametric + non-parametric) ───────────────
test_configs = [
    ("Paired t-test",              "ttest",    "Pupil_barchart_ttest.png"),
    ("Wilcoxon signed-rank test",  "wilcoxon", "Pupil_barchart_wilcoxon.png"),
]

for test_name, test_type, out_fname in test_configs:
    print(f"\n--- {test_name} ---")
    bar_width = 0.6

    # ── Phase 1: collect all t-test p-values for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _raw_ps, _keys = [], []
        for gi_a, gi_b in COMPARISON_PAIRS:
            vals_a = pupil_arrays[GROUPS[gi_a]]
            vals_b = pupil_arrays[GROUPS[gi_b]]
            if len(vals_a) >= 2 and len(vals_b) >= 2:
                _, p = stats.ttest_rel(vals_a, vals_b)
                _raw_ps.append(p)
                _keys.append((0, 0, gi_a, gi_b))
        if _raw_ps:
            _adjs = holm_bonferroni(np.array(_raw_ps))
            adj_map = {k: float(a) for k, a in zip(_keys, _adjs)}

    fig, ax = plt.subplots(figsize=(10, 8))

    bar_positions = {}
    bar_tops = {}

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

        bar_positions[gi] = gi
        bar_tops[gi] = mean_val + sem_val

    # ── Significance brackets ──
    brackets = []
    for gi_a, gi_b in COMPARISON_PAIRS:
        vals_a = pupil_arrays[GROUPS[gi_a]]
        vals_b = pupil_arrays[GROUPS[gi_b]]
        if len(vals_a) < 2 or len(vals_b) < 2:
            continue

        if test_type == "ttest":
            t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
        else:
            try:
                w_stat, p_val = stats.wilcoxon(vals_a, vals_b)
            except ValueError:
                continue

        label = sig_label(p_val)
        if label is None:
            print(f"  {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} (n.s.)")
            continue

        span = abs(gi_b - gi_a)
        p_adj = adj_map.get((0, 0, gi_a, gi_b))
        disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
        brackets.append((span, gi_a, gi_b, disp, p_val))
        print(f"  {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} {label}")

    # Sort by span (narrowest first)
    brackets.sort(key=lambda b: (b[0], b[4]))

    cluster_max = max(bar_tops.values(), default=0)
    step = cluster_max * 0.05
    h = cluster_max * 0.012
    y_base = cluster_max + step * 0.8

    for bi, (span, gi_a, gi_b, label, p_val) in enumerate(brackets):
        y = y_base + bi * step
        draw_sig_bracket(ax, gi_a, gi_b, y, h, label)

    # Legend
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[gi],
               alpha=0.75, edgecolor="white",
               label=f"{g} (n={len(pupil_arrays[g])}, "
               f"{np.mean(valid_pct_arrays[g]):.0f}% valid)")
               for gi, g in enumerate(GROUPS)]
    ax.legend(handles=handles, fontsize=9, loc="upper right")

    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS, fontsize=11)
    ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
    ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    # Headroom for brackets
    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * 1.12)

    _holm_suffix = "  |  Holm-Bonferroni corrected (adj)" if test_type == "ttest" else ""
    fig.suptitle(
        f"Pupil Diameter (ET_PupilDiameter) - TP1-TP10  |  Mean \u00b1 SEM\n"
        f"Filtered: samples <1 mm and >8 mm removed  |  "
        f"{test_name}: * p<0.05  ** p<0.01  *** p<0.001{_holm_suffix}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(BASE_DIR, "All TPs", out_fname)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)

print("\nDone!")
