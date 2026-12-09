"""
Scatter plots of Glance Count, Mean Glance Duration, and Dwell Time
for Left & Right mirrors (Class 2 + 4 combined) — TP1-TP10.

Uses merged CSVs and the raw ET_IntersectionObjectIndex column.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
COL = "ET_IntersectionObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_NAN_SAMPLES = 5          # NaN gap ≥ 5 samples (~83 ms) breaks a glance
MIN_GLANCE_MS = 50.0         # discard glances shorter than 50 ms

# Left = class 2 + class 4 on the left side; Right = same on the right
LEFT_LABELS  = {"Left (class 2)", "Left (class 4)"}
RIGHT_LABELS = {"Right (class 2)", "Right (class 4)"}
COMBINED_MAP = {}                       # label → "Left" or "Right"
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
    """Return {combined_label: [duration_ms, ...]} for Left/Right mirrors."""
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

        combined = COMBINED_MAP.get(str(v))   # "Left", "Right", or None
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
    fname = os.path.basename(f)                       # e.g. TP1_CMS_drive1.csv
    parts = fname.replace(".csv", "").split("_")      # ['TP1','CMS','drive1']
    tp = parts[0]
    if tp not in TPS_TO_INCLUDE:
        continue
    condition = parts[1]                               # CMS / Mirror
    drive_num = parts[2].replace("drive", "")          # 1 / 2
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

    # Drive section is everything between START_DRIVE and END_DRIVE
    # (merged CSVs are already trimmed to drive section)
    glance_results[name] = compute_glance_info(df[COL])
    n_left  = len(glance_results[name].get("Left", []))
    n_right = len(glance_results[name].get("Right", []))
    print(f"  {name}: Left={n_left} glances, Right={n_right} glances")

# ── Aggregate per group (CMS D1, Mirror D1, CMS D2, Mirror D2) ────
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
tp_labels       = {g: [] for g in groups}

for g in groups:
    for tp in sorted(group_glances[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        tp_labels[g].append(tp.replace("TP", ""))
        for lbl in AOI_ORDER:
            durs = group_glances[g][tp].get(lbl, [])
            if durs:
                count_arrays[g][lbl].append(len(durs))
                duration_arrays[g][lbl].append(np.mean(durs))
                dwell_arrays[g][lbl].append(sum(durs) / 1000.0)
            else:
                count_arrays[g][lbl].append(np.nan)
                duration_arrays[g][lbl].append(np.nan)
                dwell_arrays[g][lbl].append(np.nan)

# ── Plot ────────────────────────────────────────────────────────────
group_colors  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
group_markers = ["o", "o", "s", "s"]
n_groups = len(groups)
n_aoi = len(AOI_ORDER)
group_width = n_groups + 2.0
jitter_spread = 0.15

plot_configs = [
    ("Glance Count",          count_arrays,    "Count"),
    ("Mean Glance Duration",  duration_arrays, "Duration (ms)"),
    ("Dwell Time",            dwell_arrays,    "Time (s)"),
]

fig, axes = plt.subplots(1, 3, figsize=(22, 8))

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes[plot_idx]

    for gi, g in enumerate(groups):
        n_tp = len(tp_labels[g])
        if n_tp == 0:
            continue

        for ai, lbl in enumerate(AOI_ORDER):
            raw_vals = data_arrays[g][lbl]
            raw_tps  = tp_labels[g]
            valid = [(v, t) for v, t in zip(raw_vals, raw_tps) if not np.isnan(v)]
            if not valid:
                continue

            vals = [v for v, _ in valid]
            tps  = [t for _, t in valid]
            x_base = ai * group_width + gi

            np.random.seed(42 + gi * 100 + ai)
            x_jittered = x_base + np.random.uniform(-jitter_spread, jitter_spread, len(vals))

            ax.scatter(x_jittered, vals, color=group_colors[gi],
                       marker=group_markers[gi], s=60, alpha=0.7,
                       edgecolors="white", linewidth=0.5, zorder=3)

            for xi, yi, tp_num in zip(x_jittered, vals, tps):
                ax.annotate(tp_num, (xi, yi), fontsize=7, fontweight="bold",
                            color=group_colors[gi], ha="center", va="bottom",
                            xytext=(0, 4), textcoords="offset points", zorder=4)

            # Mean diamond
            mean_val = np.mean(vals)
            ax.scatter(x_base, mean_val, color=group_colors[gi],
                       marker="D", s=120, edgecolors="black", linewidth=1.2, zorder=5)

        # Legend entry
        ax.scatter([], [], color=group_colors[gi], marker=group_markers[gi],
                   s=60, edgecolors="white", label=f"{g} (n={n_tp})")

    ax.scatter([], [], color="gray", marker="D", s=120, edgecolors="black",
               linewidth=1.2, label="Mean")

    x_ticks = [i * group_width + (n_groups - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(AOI_ORDER, rotation=0, ha="center", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig.suptitle(
    "Raw Eye-Tracking Data (ET_IntersectionObjectIndex)\n"
    "Left & Right Mirrors (Class 2 + 4 Combined) - TP1-TP10",
    fontsize=15, fontweight="bold", y=1.01,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "GC_GD_DT_scatter_LeftRight.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
