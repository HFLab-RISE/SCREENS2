import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
from math import radians, sin, cos, sqrt, atan2
import shutil, tempfile

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# Helper: save HTML centered on page
def save_centered_html(fig, path):
    html = fig.to_html(config={"scrollZoom": True}, full_html=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"></head>
<body style="margin:0; display:flex; justify-content:center; align-items:center; min-height:100vh; background:#f5f5f5;">
{html}
</body></html>""")

# ── Haversine distance (meters) ──────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000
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

# ── Configuration: All 4 drives ──────────────────────────────────────────────
drives = {
    "CMS Drive 1": {
        "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (1st 2hr).csv"),
        "gps_file": os.path.join(base_dir, "CMS", "TP100_eeg_tracking-report_CMS.xlsx"),
        "gps_tmp":  "cms_gps_route.xlsx",
        "base_time": datetime(2026, 2, 25, 15, 11, 33),
        "start_drive": 870,
        "end_drive": 5890,   # Last available window (END_DRIVE outside dataset)
    },
    "CMS Drive 2": {
        "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
        "gps_file": os.path.join(base_dir, "CMS", "TP100_eeg_tracking-report_CMS.xlsx"),
        "gps_tmp":  "cms_gps_route.xlsx",
        "base_time": datetime(2026, 2, 25, 17, 24, 45),
        "start_drive": 560,
        "end_drive": 6460,
    },
    "Mirror Drive 1": {
        "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (1st 2hr).csv"),
        "gps_file": os.path.join(base_dir, "Optical", "TP100_eeg_tracking-report_mirrors.xlsx"),
        "gps_tmp":  "mirror_gps_route.xlsx",
        "base_time": datetime(2026, 2, 26, 16, 0, 16),
        "start_drive": 440,
        "end_drive": 6500,
    },
    "Mirror Drive 2": {
        "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
        "gps_file": os.path.join(base_dir, "Optical", "TP100_eeg_tracking-report_mirrors.xlsx"),
        "gps_tmp":  "mirror_gps_route.xlsx",
        "base_time": datetime(2026, 2, 26, 18, 6, 8),
        "start_drive": 310,
        "end_drive": 5900,
    },
}

metrics = [
    ("mental_workload", "Mental Workload"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
    ("motion_sickness", "Motion Sickness"),
    ("relaxation", "Relaxation"),
]

# Color scale: blue (low) → yellow (mid) → red (high)
colorscale_values = [
    [0.0, "rgb(49, 54, 149)"],    # dark blue
    [0.25, "rgb(69, 117, 180)"],  # blue
    [0.5, "rgb(255, 255, 191)"],  # yellow
    [0.75, "rgb(244, 109, 67)"],  # orange
    [1.0, "rgb(165, 0, 38)"],     # dark red
]

# Mental workload: red starts earlier so 0.3-0.4 spikes are visible
colorscale_mw = [
    [0.0, "rgb(49, 54, 149)"],    # dark blue
    [0.15, "rgb(69, 117, 180)"],  # blue
    [0.25, "rgb(255, 255, 191)"], # yellow
    [0.4, "rgb(244, 109, 67)"],   # orange
    [0.55, "rgb(165, 0, 38)"],    # dark red
    [1.0, "rgb(100, 0, 20)"],     # deep red
]

# ── Load GPS data (only once per file) ───────────────────────────────────────
gps_cache = {}
def get_gps(gps_file, gps_tmp):
    if gps_file not in gps_cache:
        gps_cache[gps_file] = load_gps(gps_file, gps_tmp)
    return gps_cache[gps_file]

# ── Build per-drive data with lat/lon for each EEG point ─────────────────────
data = {}

for drive_name, cfg in drives.items():
    gps = get_gps(cfg["gps_file"], cfg["gps_tmp"])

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
        print(f"WARNING: Not enough GPS points for {drive_name} ({len(gps_drive)} found)")
        continue

    # Interpolate lat/lon for each EEG timestamp
    gps_ts = gps_drive["timestamp_s"].values
    eeg["lat"] = np.interp(eeg["abs_ts"].values, gps_ts, gps_drive["lat"].values)
    eeg["lon"] = np.interp(eeg["abs_ts"].values, gps_ts, gps_drive["lon"].values)

    # Compute cumulative distance (km) along route
    lats_arr = eeg["lat"].values
    lons_arr = eeg["lon"].values
    dists = [0.0]
    for i in range(1, len(lats_arr)):
        dists.append(dists[-1] + haversine(lats_arr[i-1], lons_arr[i-1], lats_arr[i], lons_arr[i]))
    eeg["cum_dist_km"] = np.array(dists) / 1000.0

    data[drive_name] = eeg
    print(f"{drive_name}: {len(eeg)} EEG points mapped to GPS coordinates")

# ── Generate one Plotly map per metric ───────────────────────────────────────
# Line style per drive for distinguishability
drive_dash = {
    "CMS Drive 1": "solid",
    "CMS Drive 2": "dot",
    "Mirror Drive 1": "solid",
    "Mirror Drive 2": "dot",
}

for metric_col, metric_label in metrics:
    fig = go.Figure()

    # Pick colorscale: shifted version for mental workload
    cs = colorscale_mw if metric_col == "mental_workload" else colorscale_values

    # Add a persistent colorbar via an invisible dummy trace (stays when toggling drives)
    first_df = list(data.values())[0]
    fig.add_trace(go.Scattermapbox(
        lat=[first_df["lat"].iloc[0]],
        lon=[first_df["lon"].iloc[0]],
        mode="markers",
        marker=dict(
            size=0, opacity=0,
            color=[0.5],
            colorscale=cs,
            cmin=0, cmax=1,
            colorbar=dict(
                title=dict(text=metric_label),
                x=1.02, len=0.9, thickness=15,
            ),
            showscale=True,
        ),
        showlegend=False,
        hoverinfo="skip",
    ))

    for drive_name, df in data.items():
        vals = df[metric_col].values
        lats = df["lat"].values
        lons = df["lon"].values

        fig.add_trace(go.Scattermapbox(
            lat=lats,
            lon=lons,
            mode="markers+lines",
            marker=dict(
                size=8,
                color=vals,
                colorscale=cs,
                cmin=0,
                cmax=1,
                showscale=False,
            ),
            line=dict(width=2),
            name=drive_name,
            text=[f"{drive_name}<br>{metric_label}: {v:.2f}" for v in vals],
            hoverinfo="text",
        ))

    # Add distance markers (one set from CMS Drive 2, the full lap)
    if True:
        km_interval = 5  # marker every 5 km
        first_drive_name = "CMS Drive 2"
        first_df = data[first_drive_name]
        dist = first_df["cum_dist_km"].values
        max_km = int(dist[-1])
        km_marks = list(range(km_interval, max_km + 1, km_interval))
        mk_lats, mk_lons, mk_texts = [], [], []
        for km in km_marks:
            idx = np.argmin(np.abs(dist - km))
            mk_lats.append(first_df["lat"].values[idx])
            mk_lons.append(first_df["lon"].values[idx])
            mk_texts.append(f"{km} km")
        if mk_lats:
            fig.add_trace(go.Scattermapbox(
                lat=mk_lats, lon=mk_lons,
                mode="markers+text",
                marker=dict(size=10, color="black", symbol="circle"),
                text=mk_texts,
                textposition="top right",
                textfont=dict(size=11, color="black"),
                name="Distance (km)",
                hoverinfo="text",
                showlegend=True,
            ))

    # Map layout
    all_lats = np.concatenate([df["lat"].values for df in data.values()])
    all_lons = np.concatenate([df["lon"].values for df in data.values()])
    center_lat = all_lats.mean()
    center_lon = all_lons.mean()

    fig.update_layout(
        title=dict(
            text=f"GPS Route — {metric_label} (All Drives)",
            font=dict(size=20),
        ),
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=9,
        ),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(255,255,255,0.8)",
            font=dict(size=12),
        ),
        width=1600,
        height=1000,
        margin=dict(l=0, r=100, t=50, b=0),
    )

    # Save as HTML
    filename = f"gps_route_{metric_col}.html"
    save_path = os.path.join(base_dir, filename)
    save_centered_html(fig, save_path)
    print(f"Saved: {save_path}")

# ── Generate individual per-drive maps ────────────────────────────────────────
drive_short = {
    "CMS Drive 1": "cms_d1",
    "CMS Drive 2": "cms_d2",
    "Mirror Drive 1": "mirror_d1",
    "Mirror Drive 2": "mirror_d2",
}

for drive_name, df in data.items():
    for metric_col, metric_label in metrics:
        vals = df[metric_col].values
        lats = df["lat"].values
        lons = df["lon"].values

        cs_ind = colorscale_mw if metric_col == "mental_workload" else colorscale_values

        fig_ind = go.Figure()
        fig_ind.add_trace(go.Scattermapbox(
            lat=lats, lon=lons,
            mode="markers+lines",
            marker=dict(
                size=8, color=vals,
                colorscale=cs_ind,
                cmin=0, cmax=1,
                colorbar=dict(title=metric_label, x=1.02, len=0.9),
                showscale=True,
            ),
            line=dict(width=2),
            name=drive_name,
            text=[f"{metric_label}: {v:.2f}" for v in vals],
            hoverinfo="text",
        ))

        # Distance markers for mental workload individual maps
        if metric_col == "mental_workload":
            dist = df["cum_dist_km"].values
            max_km = int(dist[-1])
            km_marks = list(range(5, max_km + 1, 5))
            mk_lats, mk_lons, mk_texts = [], [], []
            for km in km_marks:
                idx = np.argmin(np.abs(dist - km))
                mk_lats.append(lats[idx])
                mk_lons.append(lons[idx])
                mk_texts.append(f"{km} km")
            if mk_lats:
                fig_ind.add_trace(go.Scattermapbox(
                    lat=mk_lats, lon=mk_lons,
                    mode="markers+text",
                    marker=dict(size=10, color="black", symbol="circle"),
                    text=mk_texts,
                    textposition="top right",
                    textfont=dict(size=11, color="black"),
                    name="Distance",
                    hoverinfo="text",
                    showlegend=False,
                ))

        fig_ind.update_layout(
            title=dict(
                text=f"GPS Route — {metric_label} ({drive_name})",
                font=dict(size=20),
            ),
            mapbox=dict(
                style="carto-positron",
                center=dict(lat=lats.mean(), lon=lons.mean()),
                zoom=9,
            ),
            width=1600, height=1000,
            margin=dict(l=0, r=100, t=50, b=0),
        )

        fname = f"gps_route_{metric_col}_{drive_short[drive_name]}.html"
        save_path = os.path.join(base_dir, fname)
        save_centered_html(fig_ind, save_path)
        print(f"Saved: {save_path}")

print("\nDone! Open the HTML files in a browser to explore.")
