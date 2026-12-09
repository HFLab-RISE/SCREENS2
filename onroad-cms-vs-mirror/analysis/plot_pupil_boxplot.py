"""
Boxplots of Pupil Diameter (ET_PupilDiameter) across all 4 drives.
Data from raw EEG CSVs, filtered to START_DRIVE–END_DRIVE range.
Values converted from meters to mm, zero/invalid values excluded.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

PUPIL_COL = "ET_PupilDiameter"

# ── Drive configurations ────────────────────────────────────────────────────
drives = {
    "CMS Drive 1": {
        "raw_eeg": os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive1.csv"),
        "start_drive": 870,
        "end_drive": 5890,
    },
    "CMS Drive 2": {
        "raw_eeg": os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive2.csv"),
        "start_drive": 560,
        "end_drive": 6460,
    },
    "Mirror Drive 1": {
        "raw_eeg": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive1.csv"),
        "start_drive": 440,
        "end_drive": 6500,
    },
    "Mirror Drive 2": {
        "raw_eeg": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive2.csv"),
        "start_drive": 310,
        "end_drive": 5900,
    },
}

# ── Load pupil data ─────────────────────────────────────────────────────────
pupil_data = {}

for drive_name, cfg in drives.items():
    print(f"Loading {drive_name}...")

    # Find header row
    header_row = 29
    with open(cfg["raw_eeg"], "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                header_row = i
                break

    raw = pd.read_csv(cfg["raw_eeg"], skiprows=header_row, low_memory=False,
                      usecols=["Timestamp", PUPIL_COL])
    raw["ts_sec"] = raw["Timestamp"] / 1000.0

    # Filter to drive range, non-null, non-zero
    pup = raw[raw[PUPIL_COL].notna()].copy()
    pup = pup[(pup["ts_sec"] >= cfg["start_drive"]) & (pup["ts_sec"] <= cfg["end_drive"])]
    pup = pup[pup[PUPIL_COL] > 0]

    # Convert m → mm
    vals = pup[PUPIL_COL].values * 1000.0
    pupil_data[drive_name] = vals
    print(f"  {len(vals)} samples, range: {vals.min():.2f} – {vals.max():.2f} mm, "
          f"median: {np.median(vals):.2f} mm")

# ── Plot 1: All 4 drives side by side ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))

labels = list(pupil_data.keys())
data = [pupil_data[k] for k in labels]

# Colours: CMS = blue tones, Mirror = green tones
colors = ["#4185be", "#6ab0e3", "#4caf50", "#81c784"]

bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6,
                showfliers=False,  # hide outliers for cleaner look
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1.5),
                capprops=dict(linewidth=1.5))

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

ax.set_ylabel("Pupil Diameter (mm)", fontsize=13)
ax.set_title("Pupil Diameter — All Drives", fontsize=16, fontweight="bold")
ax.tick_params(axis="both", labelsize=11)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax.grid(axis="y", alpha=0.3)

# Add sample counts below labels
for i, (name, vals) in enumerate(pupil_data.items()):
    ax.text(i + 1, ax.get_ylim()[0] - 0.05, f"n={len(vals):,}",
            ha="center", va="top", fontsize=9, color="gray")

plt.tight_layout()
plt.show(block=False)
print(f"\nShowing: All Drives")

# ── Plot 2: CMS vs Mirror (drives combined) ─────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(7, 6))

cms_all = np.concatenate([pupil_data["CMS Drive 1"], pupil_data["CMS Drive 2"]])
mirror_all = np.concatenate([pupil_data["Mirror Drive 1"], pupil_data["Mirror Drive 2"]])

bp2 = ax2.boxplot([cms_all, mirror_all],
                   labels=["CMS (both drives)", "Mirror (both drives)"],
                   patch_artist=True, widths=0.5,
                   showfliers=False,
                   medianprops=dict(color="black", linewidth=2),
                   whiskerprops=dict(linewidth=1.5),
                   capprops=dict(linewidth=1.5))

bp2["boxes"][0].set_facecolor("#4185be")
bp2["boxes"][0].set_alpha(0.8)
bp2["boxes"][1].set_facecolor("#4caf50")
bp2["boxes"][1].set_alpha(0.8)

ax2.set_ylabel("Pupil Diameter (mm)", fontsize=13)
ax2.set_title("Pupil Diameter — CMS vs Mirror", fontsize=16, fontweight="bold")
ax2.tick_params(axis="both", labelsize=11)
ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax2.grid(axis="y", alpha=0.3)

ax2.text(1, ax2.get_ylim()[0] - 0.05, f"n={len(cms_all):,}",
         ha="center", va="top", fontsize=9, color="gray")
ax2.text(2, ax2.get_ylim()[0] - 0.05, f"n={len(mirror_all):,}",
         ha="center", va="top", fontsize=9, color="gray")

plt.tight_layout()
plt.show(block=False)
print(f"Showing: CMS vs Mirror")

# ── Plot 3: Drive 1 vs Drive 2 (conditions combined) ────────────────────────
fig3, ax3 = plt.subplots(figsize=(7, 6))

d1_all = np.concatenate([pupil_data["CMS Drive 1"], pupil_data["Mirror Drive 1"]])
d2_all = np.concatenate([pupil_data["CMS Drive 2"], pupil_data["Mirror Drive 2"]])

bp3 = ax3.boxplot([d1_all, d2_all],
                   labels=["Drive 1 (CMS+Mirror)", "Drive 2 (CMS+Mirror)"],
                   patch_artist=True, widths=0.5,
                   showfliers=False,
                   medianprops=dict(color="black", linewidth=2),
                   whiskerprops=dict(linewidth=1.5),
                   capprops=dict(linewidth=1.5))

bp3["boxes"][0].set_facecolor("#ff9800")
bp3["boxes"][0].set_alpha(0.8)
bp3["boxes"][1].set_facecolor("#9c27b0")
bp3["boxes"][1].set_alpha(0.8)

ax3.set_ylabel("Pupil Diameter (mm)", fontsize=13)
ax3.set_title("Pupil Diameter — Drive 1 vs Drive 2", fontsize=16, fontweight="bold")
ax3.tick_params(axis="both", labelsize=11)
ax3.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax3.grid(axis="y", alpha=0.3)

ax3.text(1, ax3.get_ylim()[0] - 0.05, f"n={len(d1_all):,}",
         ha="center", va="top", fontsize=9, color="gray")
ax3.text(2, ax3.get_ylim()[0] - 0.05, f"n={len(d2_all):,}",
         ha="center", va="top", fontsize=9, color="gray")

plt.tight_layout()
plt.show()
print(f"Showing: Drive 1 vs Drive 2")

print("\nDone!")
