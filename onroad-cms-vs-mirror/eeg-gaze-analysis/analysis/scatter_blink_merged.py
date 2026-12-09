"""
Scatter plot of Blink Rate and Mean Blink Duration per condition — TP1-TP10.
Uses merged CSVs, ET_EyelidOpening column.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
COL = "ET_EyelidOpening"
SAMPLE_RATE_HZ = 60.0
BLINK_MIN_MS = 50
BLINK_MAX_MS = 1000

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)]
GROUPS = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
GROUP_COLORS  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
GROUP_MARKERS = ["o", "o", "s", "s"]


# ── Helpers ─────────────────────────────────────────────────────────
def detect_blinks(eyelid_vals, timestamps_sec):
    """Detect blinks and return list of durations in ms."""
    median_opening = np.median(eyelid_vals)
    blink_thresh = median_opening * 0.5
    in_blink = eyelid_vals < blink_thresh
    blink_durations = []
    in_b = False
    b_start_idx = 0
    for bi in range(len(in_blink)):
        if in_blink[bi] and not in_b:
            b_start_idx = bi
            in_b = True
        elif not in_blink[bi] and in_b:
            dur_ms = (bi - b_start_idx) / SAMPLE_RATE_HZ * 1000.0
            if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                blink_durations.append(dur_ms)
            in_b = False
    return blink_durations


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

# ── Compute blink metrics per drive ─────────────────────────────────
rate_arrays    = {g: [] for g in GROUPS}
dur_arrays     = {g: [] for g in GROUPS}
tp_labels      = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=["Timestamp", COL])
    eyl = df[df[COL].notna()].copy()
    eyl_vals = pd.to_numeric(eyl[COL], errors="coerce").values
    eyl_ts = eyl["Timestamp"].values / 1000.0  # to seconds

    valid = ~np.isnan(eyl_vals)
    eyl_vals = eyl_vals[valid]
    eyl_ts = eyl_ts[valid]

    if len(eyl_vals) < 100:
        continue

    blink_durs = detect_blinks(eyl_vals, eyl_ts)
    drive_dur_min = (eyl_ts[-1] - eyl_ts[0]) / 60.0
    blink_rate = len(blink_durs) / drive_dur_min if drive_dur_min > 0 else 0
    mean_dur = np.mean(blink_durs) if blink_durs else 0

    g = f"{d['condition']} D{d['drive']}"
    rate_arrays[g].append(blink_rate)
    dur_arrays[g].append(mean_dur)
    tp_labels[g].append(d["tp"].replace("TP", ""))
    print(f"  {d['name']}: {len(blink_durs)} blinks, "
          f"rate={blink_rate:.1f}/min, mean dur={mean_dur:.0f} ms")

# ── Scatter Plot ────────────────────────────────────────────────────
jitter_spread = 0.12

plot_configs = [
    ("Blink Rate",          rate_arrays, "Blinks / min"),
    ("Mean Blink Duration", dur_arrays,  "Duration (ms)"),
]

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes[plot_idx]

    for gi, g in enumerate(GROUPS):
        vals = data_arrays[g]
        tps = tp_labels[g]
        if not vals:
            continue

        np.random.seed(42 + gi * 100)
        x_jittered = gi + np.random.uniform(-jitter_spread, jitter_spread, len(vals))

        ax.scatter(x_jittered, vals, color=GROUP_COLORS[gi],
                   marker=GROUP_MARKERS[gi], s=80, alpha=0.7,
                   edgecolors="white", linewidth=0.5, zorder=3)

        for xi, yi, tp_num in zip(x_jittered, vals, tps):
            ax.annotate(tp_num, (xi, yi), fontsize=8, fontweight="bold",
                        color=GROUP_COLORS[gi], ha="center", va="bottom",
                        xytext=(0, 5), textcoords="offset points", zorder=4)

        mean_val = np.mean(vals)
        ax.scatter(gi, mean_val, color=GROUP_COLORS[gi],
                   marker="D", s=140, edgecolors="black", linewidth=1.2, zorder=5)

        ax.scatter([], [], color=GROUP_COLORS[gi], marker=GROUP_MARKERS[gi],
                   s=80, edgecolors="white", label=f"{g} (n={len(vals)})")

    ax.scatter([], [], color="gray", marker="D", s=140, edgecolors="black",
               linewidth=1.2, label="Mean")

    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig.suptitle(
    "Blink Metrics (ET_EyelidOpening) - TP1-TP10\n"
    f"Blink: 50-1000 ms eyelid closure below 50% of median opening",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "Blink_scatter.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
