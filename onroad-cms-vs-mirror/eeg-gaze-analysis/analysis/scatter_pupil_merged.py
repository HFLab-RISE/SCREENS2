"""
Scatter plot of Mean Pupil Diameter per condition — TP1-TP10.
Uses merged CSVs, ET_PupilDiameter column.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
pupil_arrays    = {g: [] for g in GROUPS}
valid_pct_arrays = {g: [] for g in GROUPS}
tp_labels       = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=[COL])
    raw = pd.to_numeric(df[COL], errors="coerce").dropna()
    # Convert to mm if values are in metres (< 0.1)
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
    tp_labels[g].append(d["tp"].replace("TP", ""))
    print(f"  {d['name']}: mean pupil = {mean_pupil:.2f} mm  "
          f"(valid={pct_valid:.1f}%, {len(vals)}/{n_total})")

# ── Scatter Plot ────────────────────────────────────────────────────
jitter_spread = 0.12

fig, ax = plt.subplots(figsize=(10, 8))

for gi, g in enumerate(GROUPS):
    vals = pupil_arrays[g]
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

    # Mean diamond
    mean_val = np.mean(vals)
    ax.scatter(gi, mean_val, color=GROUP_COLORS[gi],
               marker="D", s=140, edgecolors="black", linewidth=1.2, zorder=5)

    mean_valid = np.mean(valid_pct_arrays[g])
    ax.scatter([], [], color=GROUP_COLORS[gi], marker=GROUP_MARKERS[gi],
               s=80, edgecolors="white",
               label=f"{g} (n={len(vals)}, {mean_valid:.0f}% valid)")

ax.scatter([], [], color="gray", marker="D", s=140, edgecolors="black",
           linewidth=1.2, label="Mean")

ax.set_xticks(range(len(GROUPS)))
ax.set_xticklabels(GROUPS, fontsize=11)
ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.suptitle(
    "Pupil Diameter (ET_PupilDiameter) - TP1-TP10\n"
    "Filtered: samples <1 mm and >8 mm removed (blink/tracking-loss artifacts)",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "Pupil_scatter.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
