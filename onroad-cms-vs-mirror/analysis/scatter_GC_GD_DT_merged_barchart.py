"""
Bar charts with SEM error bars of Glance Count, Mean Glance Duration, and Dwell Time
for Left & Right mirrors (Class 2 + 4 combined) — TP1-TP10.

Uses merged CSVs and the raw ET_IntersectionObjectIndex column.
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
COL = "ET_IntersectionObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_NAN_SAMPLES = 5          # NaN gap >= 5 samples (~83 ms) breaks a glance
MIN_GLANCE_MS = 50.0         # discard glances shorter than 50 ms

LEFT_LABELS  = {"Left (class 2)", "Left (class 4)"}
RIGHT_LABELS = {"Right (class 2)", "Right (class 4)"}
COMBINED_MAP = {}
for lbl in LEFT_LABELS:  COMBINED_MAP[lbl] = "Left"
for lbl in RIGHT_LABELS: COMBINED_MAP[lbl] = "Right"

AOI_ORDER = ["Left", "Right"]

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)]


# ── Helpers ─────────────────────────────────────────────────────────
def compute_glance_info(series):
    vals = series.values
    durations = {}
    run_len = 0
    nan_run = 0
    prev_lbl = None

    def flush(lbl, length):
        if lbl is not None and length > 0:
            dur_ms = length / SAMPLE_RATE_HZ * 1000.0
            if dur_ms >= MIN_GLANCE_MS:
                durations.setdefault(lbl, []).append(dur_ms)

    for v in vals:
        if pd.isna(v) or v == "":
            nan_run += 1
            continue
        if nan_run > 0:
            if nan_run >= MIN_NAN_SAMPLES:
                flush(prev_lbl, run_len)
                prev_lbl = None
                run_len = 0
            nan_run = 0
        combined = COMBINED_MAP.get(str(v))
        if combined == prev_lbl:
            run_len += 1
        else:
            flush(prev_lbl, run_len)
            prev_lbl = combined
            run_len = 1 if combined is not None else 0
            if combined is None:
                prev_lbl = None
    flush(prev_lbl, run_len)
    return durations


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

print(f"Found {len(drives)} merged CSV files for {', '.join(TPS_TO_INCLUDE)}")

# ── Compute glance metrics per drive ────────────────────────────────
glance_results = {}
for d in drives:
    name = d["name"]
    df = pd.read_csv(d["path"], low_memory=False, usecols=["Timestamp", COL])
    glance_results[name] = compute_glance_info(df[COL])
    n_left  = len(glance_results[name].get("Left", []))
    n_right = len(glance_results[name].get("Right", []))
    print(f"  {name}: Left={n_left} glances, Right={n_right} glances")

# ── Aggregate per group ─────────────────────────────────────────────
groups = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
group_glances = {g: {} for g in groups}

for d in drives:
    name = d["name"]
    if name not in glance_results:
        continue
    tp = d["tp"]
    g = f"{d['condition']} D{d['drive']}"
    if tp not in group_glances[g]:
        group_glances[g][tp] = {lbl: [] for lbl in AOI_ORDER}
    for lbl in AOI_ORDER:
        group_glances[g][tp][lbl].extend(glance_results[name].get(lbl, []))

# Build per-TP arrays
count_arrays    = {g: {lbl: [] for lbl in AOI_ORDER} for g in groups}
duration_arrays = {g: {lbl: [] for lbl in AOI_ORDER} for g in groups}
dwell_arrays    = {g: {lbl: [] for lbl in AOI_ORDER} for g in groups}

for g in groups:
    for tp in sorted(group_glances[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        for lbl in AOI_ORDER:
            durs = group_glances[g][tp].get(lbl, [])
            if durs:
                count_arrays[g][lbl].append(len(durs))
                duration_arrays[g][lbl].append(np.mean(durs))
                dwell_arrays[g][lbl].append(sum(durs) / 1000.0)

# ── Bar Chart with SEM ──────────────────────────────────────────────
group_colors = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
n_groups = len(groups)
n_aoi = len(AOI_ORDER)
bar_width = 0.18
group_spacing = 1.0     # spacing between Left / Right clusters

plot_configs = [
    ("Glance Count",          count_arrays,    "Count"),
    ("Mean Glance Duration",  duration_arrays, "Duration (ms)"),
    ("Dwell Time",            dwell_arrays,    "Time (s)"),
]

# Pairs to compare (index into groups list):
# 0=CMS D1, 1=Mirror D1, 2=CMS D2, 3=Mirror D2
comparison_pairs = [
    (0, 1),  # CMS D1 vs Mirror D1
    (2, 3),  # CMS D2 vs Mirror D2
    (0, 2),  # CMS D1 vs CMS D2
    (1, 3),  # Mirror D1 vs Mirror D2
]


def sig_label(p):
    """Return significance star label."""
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
    """Draw a significance bracket between two bar positions."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black",
            linewidth=1.0, zorder=6)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom",
            fontsize=7, fontweight="bold", zorder=6)


# ── Phase 1: collect t-test p-values per cluster (n=4) for Holm correction ──
adj_map = {}
_cluster_ps = {}  # cluster_key -> list of (full_key, p)
for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    for ai, lbl in enumerate(AOI_ORDER):
        for gi_a, gi_b in comparison_pairs:
            vals_a = [v for v in data_arrays[groups[gi_a]][lbl] if not np.isnan(v)]
            vals_b = [v for v in data_arrays[groups[gi_b]][lbl] if not np.isnan(v)]
            if len(vals_a) >= 2 and len(vals_b) >= 2:
                _, p = stats.ttest_rel(vals_a, vals_b)
                _cluster_key = (plot_idx, ai)
                _full_key = (plot_idx, ai, gi_a, gi_b)
                _cluster_ps.setdefault(_cluster_key, []).append((_full_key, p))
for _cluster_key, _items in _cluster_ps.items():
    _ps = [_it[1] for _it in _items]
    _adjs = holm_bonferroni(np.array(_ps))
    for (_full_key, _), _adj in zip(_items, _adjs):
        adj_map[_full_key] = float(_adj)

fig, axes = plt.subplots(1, 3, figsize=(22, 9))

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes[plot_idx]

    # Store bar positions and top values for bracket placement
    bar_positions = {}   # (ai, gi) → x position
    bar_tops = {}        # (ai, gi) → mean + sem

    for ai, lbl in enumerate(AOI_ORDER):
        for gi, g in enumerate(groups):
            vals = [v for v in data_arrays[g][lbl] if not np.isnan(v)]
            if not vals:
                continue
            mean_val = np.mean(vals)
            sem_val = stats.sem(vals) if len(vals) > 1 else 0
            pos = ai * group_spacing + (gi - (n_groups - 1) / 2) * bar_width

            ax.bar(pos, mean_val, width=bar_width, color=group_colors[gi],
                   alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
            ax.errorbar(pos, mean_val, yerr=sem_val, color="black",
                        capsize=4, capthick=1.2, linewidth=1.2, zorder=4,
                        fmt="none")

            bar_positions[(ai, gi)] = pos
            bar_tops[(ai, gi)] = mean_val + sem_val

    # ── Significance brackets ──
    for ai, lbl in enumerate(AOI_ORDER):
        # Collect all brackets for this AoI cluster, sorted by span
        brackets = []
        for gi_a, gi_b in comparison_pairs:
            vals_a = [v for v in data_arrays[groups[gi_a]][lbl] if not np.isnan(v)]
            vals_b = [v for v in data_arrays[groups[gi_b]][lbl] if not np.isnan(v)]
            if len(vals_a) < 2 or len(vals_b) < 2:
                continue
            t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
            label = sig_label(p_val)
            if label is None:
                continue
            x1 = bar_positions.get((ai, gi_a))
            x2 = bar_positions.get((ai, gi_b))
            if x1 is None or x2 is None:
                continue
            span = abs(gi_b - gi_a)
            p_adj = adj_map.get((plot_idx, ai, gi_a, gi_b))
            disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
            brackets.append((span, x1, x2, gi_a, gi_b, disp, p_val))
            print(f"  {title} | {lbl}: {groups[gi_a]} vs {groups[gi_b]}  "
                  f"p={p_val:.4f} {label}")

        # Sort by span (narrowest first) so they stack neatly
        brackets.sort(key=lambda b: (b[0], b[6]))

        # Get the max bar top in this cluster for bracket baseline
        cluster_max = max(
            (bar_tops.get((ai, gi), 0) for gi in range(n_groups)), default=0
        )
        y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
        if y_range == 0:
            y_range = cluster_max
        step = cluster_max * 0.07       # vertical spacing between brackets
        h = cluster_max * 0.02          # bracket arm height
        y_base = cluster_max + step * 0.5

        for bi, (span, x1, x2, gi_a, gi_b, label, p_val) in enumerate(brackets):
            y = y_base + bi * step
            draw_sig_bracket(ax, x1, x2, y, h, label)

    # Legend
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=group_colors[gi],
               alpha=0.75, edgecolor="white",
               label=f"{g} (n={len(count_arrays[g]['Left'])})")
               for gi, g in enumerate(groups)]
    ax.legend(handles=handles, fontsize=8, loc="upper right")

    ax.set_xticks([i * group_spacing for i in range(n_aoi)])
    ax.set_xticklabels(AOI_ORDER, rotation=0, ha="center", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    # Add extra headroom for brackets
    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * 1.15)

fig.suptitle(
    "Raw Eye-Tracking Data (ET_IntersectionObjectIndex)\n"
    "Left & Right Mirrors (Class 2 + 4 Combined) - TP1-TP10  |  Mean \u00b1 SEM\n"
    "Paired t-test: * p<0.05  ** p<0.01  *** p<0.001  |  Holm-Bonferroni per cluster (n=4, adj)",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "GC_GD_DT_barchart_LeftRight.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
