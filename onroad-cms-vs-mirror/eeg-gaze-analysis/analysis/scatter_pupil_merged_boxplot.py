"""
Box plot of Mean Pupil Diameter per condition — TP1-TP10.
Uses merged CSVs, ET_PupilDiameter column.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=[COL])
    raw = pd.to_numeric(df[COL], errors="coerce").dropna()
    if raw.median() < 0.1:
        raw = raw * 1000.0
    n_total = len(raw)
    vals = raw[(raw >= 1.0) & (raw <= 8.0)]
    pct_valid = len(vals) / n_total * 100
    mean_pupil = vals.mean()
    g = f"{d['condition']} D{d['drive']}"
    pupil_arrays[g].append(mean_pupil)
    valid_pct_arrays[g].append(pct_valid)
    print(f"  {d['name']}: mean pupil = {mean_pupil:.2f} mm  "
          f"(valid={pct_valid:.1f}%)")

# ── Box Plot ────────────────────────────────────────────────────────
box_width = 0.55

fig, ax = plt.subplots(figsize=(10, 8))

for gi, g in enumerate(GROUPS):
    vals = pupil_arrays[g]
    if not vals:
        continue
    bp = ax.boxplot(
        vals, positions=[gi], widths=box_width,
        patch_artist=True, showmeans=True,
        meanprops=dict(marker="D", markerfacecolor=GROUP_COLORS[gi],
                       markeredgecolor="black", markersize=9),
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="gray"),
        capprops=dict(color="gray"),
        flierprops=dict(marker="o", markerfacecolor=GROUP_COLORS[gi],
                        markeredgecolor="white", markersize=6, alpha=0.6),
    )
    bp["boxes"][0].set_facecolor(GROUP_COLORS[gi])
    bp["boxes"][0].set_alpha(0.65)

# Legend
patches = [mpatches.Patch(facecolor=GROUP_COLORS[gi], edgecolor="gray",
           alpha=0.65, label=f"{g} (n={len(pupil_arrays[g])}, "
           f"{np.mean(valid_pct_arrays[g]):.0f}% valid)")
           for gi, g in enumerate(GROUPS)]
ax.legend(handles=patches, fontsize=9, loc="upper right")

ax.set_xticks(range(len(GROUPS)))
ax.set_xticklabels(GROUPS, fontsize=11)
ax.set_ylabel("Mean Pupil Diameter (mm)", fontsize=12)
ax.set_title("Mean Pupil Diameter per Condition", fontsize=14, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.suptitle(
    "Pupil Diameter (ET_PupilDiameter) - TP1-TP10\n"
    "Filtered: samples <1 mm and >8 mm removed (blink/tracking-loss artifacts)",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "Pupil_boxplot.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
