import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from math import radians, sin, cos, sqrt, atan2
import shutil, tempfile

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# ── Haversine distance (meters) ──────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000  # Earth radius in meters
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

# ── Load GPS helper ──────────────────────────────────────────────────────────
def load_gps(xlsx_path, tmp_name):
    tmp = os.path.join(tempfile.gettempdir(), tmp_name)
    shutil.copy2(xlsx_path, tmp)
    raw = pd.read_excel(tmp, sheet_name="Vehicle Events", header=0)
    pos = raw[raw["Event"] == "Position (1 min)"].copy()
    pos["Time"] = pd.to_datetime(pos["Time"])
    ll = pos["Latitude/Longitude"].str.split(",", expand=True).astype(float)
    pos["lat"] = ll[0]
    pos["lon"] = ll[1]
    pos = pos.sort_values("Time").reset_index(drop=True)
    pos["timestamp_s"] = pos["Time"].astype(np.int64) / 1e9
    return pos

# ── Configuration: Drive 2 only, CMS + Mirror ────────────────────────────────
conditions = {
    "CMS": {
        "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
        "gps_file": os.path.join(base_dir, "CMS", "TP100_eeg_tracking-report_CMS.xlsx"),
        "gps_tmp":  "cms_gps_d2.xlsx",
        "base_time": datetime(2026, 2, 25, 17, 24, 45),   # window 0 reference
        "start_drive": 560,                                 # START_DRIVE window
        "end_drive": 6460,                                  # END_DRIVE window
    },
    "Mirror": {
        "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
        "gps_file": os.path.join(base_dir, "Optical", "TP100_eeg_tracking-report_mirrors.xlsx"),
        "gps_tmp":  "mirror_gps_d2.xlsx",
        "base_time": datetime(2026, 2, 26, 18, 6, 8),     # window 0 reference
        "start_drive": 310,                                 # First available (EEG started late)
        "end_drive": 5900,                                  # END_DRIVE window
    },
}

metrics = [
    ("mental_workload", "Mental Workload"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
]

# ── Build per-condition data with distance x-axis ────────────────────────────
data = {}

for cond_name, cfg in conditions.items():
    label = f"{cond_name} Drive 2"

    # Load GPS
    gps = load_gps(cfg["gps_file"], cfg["gps_tmp"])

    # Load EEG, trim to START_DRIVE → END_DRIVE
    eeg = pd.read_csv(cfg["eeg_file"])
    eeg = eeg[(eeg["window"] >= cfg["start_drive"]) &
              (eeg["window"] <= cfg["end_drive"])].copy()

    # Convert EEG window → absolute datetime
    bt = cfg["base_time"]
    eeg["abs_time"] = eeg["window"].apply(lambda w: bt + timedelta(seconds=w))
    eeg["abs_ts"] = eeg["abs_time"].apply(lambda t: t.timestamp())

    # GPS points covering this drive (with margin)
    t_min = eeg["abs_time"].min() - timedelta(minutes=5)
    t_max = eeg["abs_time"].max() + timedelta(minutes=5)
    gps_drive = gps[(gps["Time"] >= t_min) & (gps["Time"] <= t_max)].copy()
    gps_drive = gps_drive.reset_index(drop=True)

    if len(gps_drive) < 2:
        print(f"WARNING: Not enough GPS points for {label} ({len(gps_drive)} found)")
        continue

    # Cumulative distance (km) for this drive segment
    cum_dist = [0.0]
    for i in range(1, len(gps_drive)):
        d = haversine(gps_drive.loc[i - 1, "lat"], gps_drive.loc[i - 1, "lon"],
                      gps_drive.loc[i, "lat"], gps_drive.loc[i, "lon"])
        cum_dist.append(cum_dist[-1] + d / 1000.0)
    gps_drive["cum_dist_km"] = cum_dist

    # Interpolate: EEG timestamp → cumulative distance
    gps_ts = gps_drive["timestamp_s"].values
    gps_dist = gps_drive["cum_dist_km"].values
    eeg["dist_km"] = np.interp(eeg["abs_ts"].values, gps_ts, gps_dist)

    # Reset 0 km at START_DRIVE
    drive_start_ts = (bt + timedelta(seconds=cfg["start_drive"])).timestamp()
    dist_at_start = float(np.interp(drive_start_ts, gps_ts, gps_dist))
    eeg["dist_km"] = eeg["dist_km"] - dist_at_start

    data[label] = eeg
    print(f"{label}: {len(eeg)} EEG points, {len(gps_drive)} GPS points, "
          f"dist offset={dist_at_start:.1f} km, "
          f"range: {eeg['dist_km'].iloc[0]:.1f} – {eeg['dist_km'].iloc[-1]:.1f} km")

# ── Colors and styles ────────────────────────────────────────────────────────
colors = {
    "CMS Drive 2":    "#e91e78",
    "Mirror Drive 2": "#e67e22",
}
line_styles = {
    "CMS Drive 2":    {"linestyle": "-",  "marker": "o", "markersize": 3},
    "Mirror Drive 2": {"linestyle": "--", "marker": "s", "markersize": 3},
}

# ── Plot ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(16, 24), sharex=False)

for i, (ax, (metric, ylabel)) in enumerate(zip(axes, metrics)):
    for label, df in data.items():
        c = colors[label]
        ls = line_styles[label]
        ax.plot(df["dist_km"], df[metric],
                color=c, linewidth=1.2, alpha=0.8,
                linestyle=ls["linestyle"],
                label=label if i == 0 else None)

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(True, alpha=0.3)

axes[0].legend(fontsize=10, loc="upper right", ncol=2)
fig.suptitle("EEG Metrics vs Distance — Drive 2 (CMS vs Mirror)",
             fontsize=18, fontweight="bold", y=0.995)
axes[-1].set_xlabel("Distance (km)", fontsize=16)
axes[-1].tick_params(axis='x', labelsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.subplots_adjust(hspace=0.35)
save_path = os.path.join(base_dir, "drive2_cms_mirror_distance.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
