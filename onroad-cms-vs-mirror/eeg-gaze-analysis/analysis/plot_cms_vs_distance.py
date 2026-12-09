import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from math import radians, sin, cos, sqrt, atan2

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# ── Haversine distance (meters) ──────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000  # Earth radius in meters
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

# ── GPS data ─────────────────────────────────────────────────────────────────
gps_path = os.path.join(base_dir, "CMS", "TP100_eeg_tracking-report_CMS.xlsx")
import shutil, tempfile
gps_tmp = os.path.join(tempfile.gettempdir(), "cms_gps_plot.xlsx")
shutil.copy2(gps_path, gps_tmp)
gps_raw = pd.read_excel(gps_tmp, sheet_name="Vehicle Events", header=0)

# Keep only "Position (1 min)" rows with valid lat/lon
gps = gps_raw[gps_raw["Event"] == "Position (1 min)"].copy()
gps["Time"] = pd.to_datetime(gps["Time"])

# Parse lat/lon from "lat, lon" string
latlon = gps["Latitude/Longitude"].str.split(",", expand=True).astype(float)
gps["lat"] = latlon[0]
gps["lon"] = latlon[1]
gps = gps.sort_values("Time").reset_index(drop=True)

# Cumulative distance (km)
dists = [0.0]
for i in range(1, len(gps)):
    d = haversine(gps.loc[i - 1, "lat"], gps.loc[i - 1, "lon"],
                  gps.loc[i, "lat"], gps.loc[i, "lon"])
    dists.append(d)
gps["seg_dist_m"] = dists
gps["timestamp_s"] = gps["Time"].astype(np.int64) / 1e9  # Unix seconds

# ── EEG base times (window 0 reference) ──────────────────────────────────────
# User-confirmed: first window row = base_time + first_window_value seconds
# CMS Drive 1: first row (window 610) at 15:11:33 + 610s = 15:21:43
# CMS Drive 2: first row (window 310) at 17:24:45 + 310s = 17:29:55
eeg_rec_start = {
    "CMS Drive 1": datetime(2026, 2, 25, 15, 11, 33),    # 15:11:33
    "CMS Drive 2": datetime(2026, 2, 25, 17, 24, 45),    # 17:24:45
}

# START_DRIVE / END_DRIVE window cutoffs
start_drive_window = {
    "CMS Drive 1": 870,     # START_DRIVE marker
    "CMS Drive 2": 560,     # START_DRIVE marker
}
end_drive_window = {
    "CMS Drive 1": 5890,    # N/A (outside dataset) — use last available window
    "CMS Drive 2": 6460,    # END_DRIVE marker
}

# ── EEG data ───────────────────────────────────────────────────────
eeg_files = {
    "CMS Drive 1": os.path.join(base_dir, "CMS", "CMS Mirror (1st 2hr).csv"),
    "CMS Drive 2": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
}

metrics = [
    ("mental_workload", "Mental Workload"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
]

# ── Build per-drive data with distance x-axis ────────────────────────────────
data = {}

for label in eeg_files:
    # Load EEG, trim to START_DRIVE → END_DRIVE range
    eeg = pd.read_csv(eeg_files[label])
    start_w = start_drive_window[label]
    cutoff = end_drive_window[label]
    eeg = eeg[(eeg["window"] >= start_w) & (eeg["window"] <= cutoff)].copy()

    # Convert EEG window → absolute datetime
    rec_start = eeg_rec_start[label]
    eeg["abs_time"] = eeg["window"].apply(lambda w: rec_start + timedelta(seconds=w))
    eeg["abs_ts"] = eeg["abs_time"].apply(lambda t: t.timestamp())

    # Get GPS points that fall within this drive's time range (with some margin)
    t_min = eeg["abs_time"].min() - timedelta(minutes=5)
    t_max = eeg["abs_time"].max() + timedelta(minutes=5)
    gps_drive = gps[(gps["Time"] >= t_min) & (gps["Time"] <= t_max)].copy()
    gps_drive = gps_drive.reset_index(drop=True)

    if len(gps_drive) < 2:
        print(f"WARNING: Not enough GPS points for {label} ({len(gps_drive)} found)")
        continue

    # Compute cumulative distance for this drive segment (km)
    cum_dist = [0.0]
    for i in range(1, len(gps_drive)):
        d = haversine(gps_drive.loc[i - 1, "lat"], gps_drive.loc[i - 1, "lon"],
                      gps_drive.loc[i, "lat"], gps_drive.loc[i, "lon"])
        cum_dist.append(cum_dist[-1] + d / 1000.0)  # km
    gps_drive["cum_dist_km"] = cum_dist

    # Interpolate: EEG timestamp → cumulative distance
    gps_ts = gps_drive["timestamp_s"].values
    gps_dist = gps_drive["cum_dist_km"].values
    eeg["dist_km"] = np.interp(eeg["abs_ts"].values, gps_ts, gps_dist)

    # Reset 0 km at the START_DRIVE timestamp
    drive_start_ts = (rec_start + timedelta(seconds=start_w)).timestamp()
    dist_at_start = float(np.interp(drive_start_ts, gps_ts, gps_dist))
    eeg["dist_km"] = eeg["dist_km"] - dist_at_start

    data[label] = eeg
    print(f"{label}: {len(eeg)} EEG points, {len(gps_drive)} GPS points, "
          f"dist offset={dist_at_start:.1f} km, "
          f"range: {eeg['dist_km'].iloc[0]:.1f} – {eeg['dist_km'].iloc[-1]:.1f} km")

# NOTE: CMS reversing (D2: window 6580) falls AFTER END_DRIVE (6460),
# and D1 END_DRIVE is outside the dataset. No reversing annotations on this plot.

# ── Colors and styles ────────────────────────────────────────────────────────
colors = {
    "CMS Drive 1": "#e91e78",
    "CMS Drive 2": "#b0153f",
}
line_styles = {
    "CMS Drive 1": {"linestyle": "-"},
    "CMS Drive 2": {"linestyle": "--"},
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
fig.suptitle("EEG Metrics vs Distance (CMS, Drive 1 & 2) — Trimmed at END_DRIVE",
             fontsize=18, fontweight="bold", y=0.995)
axes[-1].set_xlabel("Distance (km)", fontsize=16)
axes[-1].tick_params(axis='x', labelsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.subplots_adjust(hspace=0.35)
save_path = os.path.join(base_dir, "full_timeseries_cms_distance.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
