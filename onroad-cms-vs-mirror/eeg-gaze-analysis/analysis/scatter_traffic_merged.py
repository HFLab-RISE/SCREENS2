"""
Scatter plot of Traffic Count metrics per condition — TP1-TP10.
Uses merged CSVs, VehicleCount column.
Metrics: Mean Vehicle Count, % Time with Vehicles, Mean Count When Present.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
COL = "VehicleCount"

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

# ── Compute traffic metrics per drive ──────────────────────────────
METRICS = ["Mean Vehicle Count", "% Time with Vehicles", "Mean Count When Present"]
metric_arrays = {m: {g: [] for g in GROUPS} for m in METRICS}
tp_labels      = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=[COL])
    vc = df[COL].dropna().values

    if len(vc) < 10:
        print(f"  {d['name']}: SKIPPED (too few samples)")
        continue

    mean_vc = np.mean(vc)
    pct_present = np.sum(vc > 0) / len(vc) * 100
    mean_when_present = np.mean(vc[vc > 0]) if np.sum(vc > 0) > 0 else 0

    g = f"{d['condition']} D{d['drive']}"
    metric_arrays["Mean Vehicle Count"][g].append(mean_vc)
    metric_arrays["% Time with Vehicles"][g].append(pct_present)
    metric_arrays["Mean Count When Present"][g].append(mean_when_present)
    tp_labels[g].append(d["tp"].replace("TP", ""))

    print(f"  {d['name']}: n={len(vc)}, mean={mean_vc:.2f}, "
          f"present={pct_present:.1f}%, mean_present={mean_when_present:.2f}")

# ── Scatter Plot ────────────────────────────────────────────────────
jitter_spread = 0.12

plot_configs = [
    ("Mean Vehicle Count",       metric_arrays["Mean Vehicle Count"],       "Vehicles"),
    ("% Time with Vehicles",     metric_arrays["% Time with Vehicles"],     "% of drive time"),
    ("Mean Count When Present",  metric_arrays["Mean Count When Present"],  "Vehicles"),
]

fig, axes = plt.subplots(1, 3, figsize=(24, 8))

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
    "Traffic Count Metrics (VehicleCount) - TP1-TP10\n"
    "Sampled at ~2 Hz from driving simulator",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()

out_path = os.path.join(BASE_DIR, "All TPs", "Traffic_scatter.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.show()
print("Done!")
