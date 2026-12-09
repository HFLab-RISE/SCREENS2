"""
GPS route map -- Various Metrics -- Tabbed HTML with TP selector
Tab 1: VehicleCount along GPS route
Tab 2: Dominant AoI along GPS route
Tab 3: Pupil Diameter along GPS route
Tab 4: Blink Metrics (rate & duration) along GPS route

Auto-discovers TP1-TP10 (and TP100) CSV files.
TP selector dropdown lets user switch between participants.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
from math import radians, sin, cos, sqrt, atan2
import shutil, tempfile
import json as _json

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# ══════════════════════════════════════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════════════════════════════════════

def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def find_header_row(path):
    """Find the row starting with 'Row,' in a CSV file."""
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    return 29


def extract_base_time(csv_path):
    """Parse #Recording time line to get recording start datetime."""
    with open(csv_path, "r") as fh:
        for line in fh:
            if line.startswith("#Recording time"):
                # Format: #Recording time,Date: 2026-02-03,Time: 15:22:13.621 +01:00,...
                parts = line.split(",")
                date_str = parts[1].replace("Date: ", "").strip()
                time_part = parts[2].replace("Time: ", "").strip()
                time_local = time_part.split(".")[0]  # "15:22:13"
                return datetime.strptime(f"{date_str} {time_local}", "%Y-%m-%d %H:%M:%S")
    raise ValueError(f"No #Recording time found in {csv_path}")


def find_drive_markers(path, header_row):
    """Read START_DRIVE / END_DRIVE markers from Event Label column."""
    df = pd.read_csv(path, skiprows=header_row, low_memory=False,
                     usecols=["Timestamp", "Event Label"])
    start = None
    end = None
    for marker, target in [("START_DRIVE", "start"), ("END_DRIVE", "end")]:
        rows = df[df["Event Label"].astype(str).str.contains(marker, na=False)]
        if len(rows) > 0:
            ts_s = rows["Timestamp"].values[0] / 1000.0
            if target == "start":
                start = ts_s
            else:
                end = ts_s
    return start, end


def find_gps_file(tp, condition, base_dir):
    """Locate the GPS tracking report Excel file for a given TP and condition."""
    if condition == "CMS":
        subdir = "CMS"
        # TP100 uses different naming
        candidates = [
            os.path.join(base_dir, subdir, f"{tp}_tracking-report_CMS.xlsx"),
            os.path.join(base_dir, subdir, f"{tp}_eeg_tracking-report_CMS.xlsx"),
        ]
    else:
        subdir = "Optical"
        candidates = [
            os.path.join(base_dir, subdir, f"{tp}_tracking-report_mirrors.xlsx"),
            os.path.join(base_dir, subdir, f"{tp}_eeg_tracking-report_mirrors.xlsx"),
        ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


# ── Load GPS ────────────────────────────────────────────────────────────────
gps_cache = {}

def load_gps(xlsx_path):
    """Load GPS data from tracking report Excel (cached)."""
    if xlsx_path in gps_cache:
        return gps_cache[xlsx_path]
    # Copy to temp to avoid locking issues with OneDrive
    tmp_name = os.path.basename(xlsx_path).replace(" ", "_")
    tmp = os.path.join(tempfile.gettempdir(), f"gps_cache_{tmp_name}")
    shutil.copy2(xlsx_path, tmp)
    raw = pd.read_excel(tmp, sheet_name="Vehicle Events", header=0)
    pos = raw[raw["Event"] == "Position (1 min)"].copy()
    pos["Time"] = pd.to_datetime(pos["Time"])
    ll = pos["Latitude/Longitude"].str.split(",", expand=True).astype(float)
    pos["lat"] = ll[0]
    pos["lon"] = ll[1]
    pos = pos.sort_values("Time").reset_index(drop=True)
    # Use .timestamp() to match base_time.timestamp() timezone handling (local TZ)
    pos["timestamp_s"] = pos["Time"].apply(lambda t: t.timestamp())
    gps_cache[xlsx_path] = pos
    return pos


def align_to_gps(win_df, gps, base_time):
    """Align windowed data to GPS coordinates using interpolation."""
    if len(win_df) == 0:
        return None
    win_df = win_df.copy()
    win_df["abs_time"] = win_df["window"].apply(lambda w: base_time + timedelta(seconds=w))
    win_df["abs_ts"] = win_df["abs_time"].apply(lambda t: t.timestamp())
    t_min = win_df["abs_time"].min() - timedelta(minutes=5)
    t_max = win_df["abs_time"].max() + timedelta(minutes=5)
    gps_drive = gps[(gps["Time"] >= t_min) & (gps["Time"] <= t_max)].copy()
    gps_drive = gps_drive.reset_index(drop=True)
    if len(gps_drive) < 2:
        return None
    gps_ts = gps_drive["timestamp_s"].values
    win_df["lat"] = np.interp(win_df["abs_ts"].values, gps_ts, gps_drive["lat"].values)
    win_df["lon"] = np.interp(win_df["abs_ts"].values, gps_ts, gps_drive["lon"].values)
    lats_arr = win_df["lat"].values
    lons_arr = win_df["lon"].values
    dists = [0.0]
    for i in range(1, len(lats_arr)):
        dists.append(dists[-1] + haversine(lats_arr[i-1], lons_arr[i-1], lats_arr[i], lons_arr[i]))
    win_df["cum_dist_km"] = np.array(dists) / 1000.0
    return win_df


# ══════════════════════════════════════════════════════════════════════════
# AoI label mappings
# ══════════════════════════════════════════════════════════════════════════
aoi_labels_cms = {
    1: "Left (class 2)", 2: "Left (class 4)", 3: "Instrument cluster",
    4: "CID", 5: "Buttons", 6: "Right (class 2)", 7: "Right (class 4)",
    8: "Class 5", 9: "Class 6",
}
aoi_labels_cms_tp2 = {
    1: "Left (class 2)", 2: "Instrument cluster", 3: "CID",
    4: "Buttons", 5: "Right (class 2)", 6: "Class 5", 7: "Class 6",
}
aoi_labels_mirror = {
    1: "Instrument cluster", 2: "CID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}

function_colors = {
    "Left (class 2)":      "rgb(31, 119, 180)",
    "Left (class 4)":      "rgb(100, 160, 220)",
    "Instrument cluster":  "rgb(44, 160, 44)",
    "CID":                 "rgb(255, 127, 14)",
    "Buttons":             "rgb(214, 39, 40)",
    "Right (class 2)":     "rgb(148, 103, 189)",
    "Right (class 4)":     "rgb(190, 160, 220)",
    "Class 5":             "rgb(127, 127, 127)",
    "Class 6":             "rgb(23, 190, 207)",
}

aoi_order = [
    "Instrument cluster", "CID", "Buttons",
    "Left (class 2)", "Left (class 4)",
    "Right (class 2)", "Right (class 4)",
    "Class 5", "Class 6",
]


def get_aoi_label(aoi_id, condition, tp):
    if condition == "CMS" and tp == "TP2":
        return aoi_labels_cms_tp2.get(aoi_id, f"AoI {aoi_id}")
    elif condition == "CMS":
        return aoi_labels_cms.get(aoi_id, f"AoI {aoi_id}")
    else:
        return aoi_labels_mirror.get(aoi_id, f"AoI {aoi_id}")


# ══════════════════════════════════════════════════════════════════════════
# Load data from merged CSVs (pre-computed GPS, all metrics aligned)
# ══════════════════════════════════════════════════════════════════════════
merged_dir = os.path.join(base_dir, "merged")

# AoI name → integer mapping (reverse of label maps, for color lookup)
aoi_name_to_label = {}
for lbl in function_colors:
    aoi_name_to_label[lbl] = lbl  # merged CSVs already have string names


def load_tp_from_merged(tp, all_data_dict):
    """Load all 4 drives for a TP from merged CSVs into all_data_dict."""
    drive_map = [
        ("CMS", "1", "CMS Drive 1"),
        ("CMS", "2", "CMS Drive 2"),
        ("Mirror", "1", "Mirror Drive 1"),
        ("Mirror", "2", "Mirror Drive 2"),
    ]
    for condition, drive_num, drive_name in drive_map:
        fname = os.path.join(merged_dir, f"{tp}_{condition}_drive{drive_num}.csv")
        if not os.path.exists(fname):
            print(f"  SKIP (not found): {fname}")
            continue

        print(f"\n--- {tp} {drive_name} (merged) ---")
        df = pd.read_csv(fname, low_memory=False)

        # Filter to drive section only (between START_DRIVE and END_DRIVE)
        event_col = "EventMarker"
        start_rows = df[df[event_col] == "START_DRIVE"]
        end_rows = df[df[event_col] == "END_DRIVE"]
        if len(start_rows) == 0 or len(end_rows) == 0:
            print(f"  WARNING: Missing drive markers - skipping")
            continue
        start_idx = start_rows.index[0]
        end_idx = end_rows.index[0]
        df = df.loc[start_idx:end_idx].copy()
        df = df[df["Timestamp"].notna()].copy()

        ts_sec = df["Timestamp"].values / 1000.0
        # Round coordinates to 5 decimals (~1m precision) to reduce file size
        df["Latitude"] = df["Latitude"].round(5)
        df["Longitude"] = df["Longitude"].round(5)
        lats = df["Latitude"].values
        lons = df["Longitude"].values

        # Cumulative distance (subsampled every 60 rows to reduce GPS jitter noise)
        STEP = 60  # ~1 second at 60Hz
        key_idx = list(range(0, len(lats), STEP))
        if key_idx[-1] != len(lats) - 1:
            key_idx.append(len(lats) - 1)
        key_dist = [0.0]
        for j in range(1, len(key_idx)):
            key_dist.append(key_dist[-1] + haversine(
                lats[key_idx[j-1]], lons[key_idx[j-1]],
                lats[key_idx[j]], lons[key_idx[j]]))
        key_dist_km = np.array(key_dist) / 1000.0
        cum_dist = np.interp(np.arange(len(lats)), key_idx, key_dist_km)

        start_s = ts_sec[0]
        end_s = ts_sec[-1]
        print(f"  Drive window: {start_s:.0f}s - {end_s:.0f}s ({(end_s-start_s)/60:.1f} min)")

        # ── VehicleCount ──
        vc_mask = df["VehicleCount"].notna()
        if vc_mask.any():
            vc_df = df[vc_mask][["Timestamp", "VehicleCount", "Latitude", "Longitude"]].copy()
            vc_df["ts_sec"] = vc_df["Timestamp"] / 1000.0
            vc_df["window"] = (vc_df["ts_sec"] // WINDOW_SEC) * WINDOW_SEC
            win_vc = vc_df.groupby("window").agg({
                "VehicleCount": "mean", "Latitude": "mean", "Longitude": "mean"
            }).reset_index()
            win_vc.columns = ["window", "vehicle_count", "lat", "lon"]
            # Cumulative distance for windowed data
            wlats = win_vc["lat"].values
            wlons = win_vc["lon"].values
            wdists = [0.0]
            for i in range(1, len(wlats)):
                wdists.append(wdists[-1] + haversine(wlats[i-1], wlons[i-1], wlats[i], wlons[i]))
            win_vc["cum_dist_km"] = np.array(wdists) / 1000.0
            all_data_dict[tp]["vc"][drive_name] = win_vc
            print(f"  VehicleCount: {len(win_vc)} windows mapped")

        # ── AoI (distance-binned fractional mirror %) ──
        # v3 approach: same as v2 (50m bins, fractional mirror%) PLUS:
        #  - Minimum hit duration: drop AoI runs shorter than 50ms (demote to
        #    "No AoI" — kept in denominator so they still count as "driver was
        #    present but not looking at that AoI").
        #  - Low-speed filter: exclude samples where smoothed GPS speed < 5 km/h
        #    to remove stopped-vehicle bias (e.g., red lights, parking).
        LEFT_MIRROR = {"Left (class 2)", "Left (class 4)"}
        RIGHT_MIRROR = {"Right (class 2)", "Right (class 4)"}
        BIN_KM = 0.05       # 50m
        MIN_HIT_MS = 50.0   # min duration of a valid AoI hit
        SPEED_MIN_KMH = 5.0 # low-speed filter threshold

        aoi_col_merged = "ET_IntersectionObjectIndex"
        if aoi_col_merged in df.columns:
            raw_aoi = df[aoi_col_merged].values

            # ─ Compute per-sample smoothed speed (km/h) from GPS ─
            ts_ms = df["Timestamp"].values
            dt_s = np.diff(ts_ms) / 1000.0
            dd_km = np.diff(cum_dist)
            raw_speed = np.zeros(len(df))
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_speed[1:] = np.where(dt_s > 0, (dd_km / dt_s) * 3600.0, 0.0)
            raw_speed[0] = raw_speed[1] if len(raw_speed) > 1 else 0.0

            # Determine sample rate dynamically
            median_dt_s = float(np.median(dt_s[dt_s > 0])) if len(dt_s) > 0 else 0.01667
            median_dt_ms = median_dt_s * 1000.0
            hz = 1.0 / median_dt_s
            MIN_HIT_SAMPLES = max(1, int(round(MIN_HIT_MS / median_dt_ms)))

            # 1-second smoothing window for speed
            win = max(1, int(round(1.0 / median_dt_s)))
            speed_kmh = pd.Series(raw_speed).rolling(win, center=True, min_periods=1).mean().values
            speed_ok = speed_kmh >= SPEED_MIN_KMH

            # ─ Normalize labels (SID→CID, NaN→None) ─
            def normalize(v):
                if pd.isna(v):
                    return None
                s = str(v)
                return "CID" if s == "SID" else s

            norm_labels = np.array([normalize(v) for v in raw_aoi], dtype=object)

            # ─ Filter: drop AoI runs shorter than MIN_HIT_SAMPLES ─
            # Only demote *named* AoI short runs to None; leave "No AoI" runs alone.
            n_dropped = 0
            if len(norm_labels) > 0:
                labels_prev = np.concatenate(([None], norm_labels[:-1]))
                is_new_run = np.array([a != b for a, b in zip(norm_labels, labels_prev)])
                run_id = np.cumsum(is_new_run)
                run_series = pd.Series(run_id)
                run_lengths = run_series.groupby(run_series).transform("size").values
                is_named = np.array([lbl is not None for lbl in norm_labels])
                too_short = (run_lengths < MIN_HIT_SAMPLES) & is_named
                n_dropped = int(too_short.sum())
                if n_dropped > 0:
                    # Demote to None — excluded from mirror count AND denominator
                    # (we want only "confirmed" fixations in the analysis)
                    for i in np.where(too_short)[0]:
                        norm_labels[i] = None

            # ─ Build valid mask (has label AND passes speed filter) ─
            has_label = np.array([lbl is not None for lbl in norm_labels])
            valid = has_label & speed_ok
            n_speed_dropped = int((has_label & ~speed_ok).sum())
            print(f"  AoI filter: {hz:.0f}Hz, min_hit={MIN_HIT_SAMPLES} samples "
                  f"({MIN_HIT_MS:.0f}ms), dropped {n_dropped} brief hits, "
                  f"{n_speed_dropped} low-speed samples")

            if valid.any():
                is_left = np.array([1.0 if lbl in LEFT_MIRROR else 0.0 for lbl in norm_labels])
                is_right = np.array([1.0 if lbl in RIGHT_MIRROR else 0.0 for lbl in norm_labels])
                is_mirror = is_left + is_right

                # Distance bin index
                bin_idx = (cum_dist / BIN_KM).astype(int)

                valid_f = valid.astype(float)
                bin_df = pd.DataFrame({
                    "bin": bin_idx,
                    "valid": valid_f,
                    "is_left": is_left * valid_f,
                    "is_right": is_right * valid_f,
                    "is_mirror": is_mirror * valid_f,
                    "lat": lats,
                    "lon": lons,
                    "cum_dist_km": cum_dist,
                })
                grouped = bin_df.groupby("bin").agg({
                    "valid": "sum",
                    "is_left": "sum",
                    "is_right": "sum",
                    "is_mirror": "sum",
                    "lat": "mean",
                    "lon": "mean",
                    "cum_dist_km": "mean",
                }).reset_index()
                # Require at least a few valid samples per bin to avoid noise
                grouped = grouped[grouped["valid"] >= 3].copy()
                grouped["mirror_pct"] = 100.0 * grouped["is_mirror"] / grouped["valid"]
                grouped["left_pct"]   = 100.0 * grouped["is_left"]   / grouped["valid"]
                grouped["right_pct"]  = 100.0 * grouped["is_right"]  / grouped["valid"]

                result = grouped[["cum_dist_km", "lat", "lon",
                                  "mirror_pct", "left_pct", "right_pct"]].reset_index(drop=True)
                all_data_dict[tp]["aoi"][drive_name] = result
                print(f"  AoI: {len(result)} 50m bins, "
                      f"mean mirror={result['mirror_pct'].mean():.1f}%, "
                      f"max={result['mirror_pct'].max():.0f}%")

        # ── Pupil Diameter ──
        pupil_col_m = "ET_PupilDiameter"
        if pupil_col_m in df.columns:
            # Filter blink/tracking-loss artifacts (<1mm) and implausible (>8mm)
            # Values are in metres, so thresholds are 0.001 and 0.008
            pup_mask = df[pupil_col_m].notna() & (df[pupil_col_m] >= 0.001) & (df[pupil_col_m] <= 0.008)
            if pup_mask.any():
                pup_df = df[pup_mask][["Timestamp", pupil_col_m, "Latitude", "Longitude"]].copy()
                pup_df["ts_sec"] = pup_df["Timestamp"] / 1000.0
                pup_df["window"] = (pup_df["ts_sec"] // WINDOW_SEC) * WINDOW_SEC
                win_pup = pup_df.groupby("window").agg({
                    pupil_col_m: "mean", "Latitude": "mean", "Longitude": "mean"
                }).reset_index()
                win_pup.columns = ["window", "pupil_diameter", "lat", "lon"]
                win_pup["pupil_diameter"] = win_pup["pupil_diameter"] * 1000.0  # to mm
                wlats = win_pup["lat"].values
                wlons = win_pup["lon"].values
                wdists = [0.0]
                for i in range(1, len(wlats)):
                    wdists.append(wdists[-1] + haversine(wlats[i-1], wlons[i-1], wlats[i], wlons[i]))
                win_pup["cum_dist_km"] = np.array(wdists) / 1000.0
                all_data_dict[tp]["pupil"][drive_name] = win_pup
                print(f"  Pupil: {len(win_pup)} windows mapped")

        # ── Blink Metrics ──
        eyelid_col_m = "ET_EyelidOpening"
        if eyelid_col_m in df.columns:
            eyl_mask = df[eyelid_col_m].notna()
            if eyl_mask.any():
                eyl_df = df[eyl_mask][["Timestamp", eyelid_col_m, "Latitude", "Longitude"]].copy()
                eyl_ts = eyl_df["Timestamp"].values / 1000.0
                eyl_vals = eyl_df[eyelid_col_m].values
                eyl_lats = eyl_df["Latitude"].values
                eyl_lons = eyl_df["Longitude"].values

                median_opening = np.median(eyl_vals)
                blink_thresh = median_opening * 0.5

                in_blink = eyl_vals < blink_thresh
                blink_events = []
                in_b = False
                b_start_idx = 0
                for bi in range(len(in_blink)):
                    if in_blink[bi] and not in_b:
                        b_start_idx = bi
                        in_b = True
                    elif not in_blink[bi] and in_b:
                        dur_ms = (bi - b_start_idx) / SAMPLE_RATE_HZ * 1000.0
                        if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                            blink_events.append((eyl_ts[b_start_idx], dur_ms))
                        in_b = False

                win_starts = np.arange(start_s, end_s, BLINK_WINDOW_SEC)
                win_data = []
                for ws in win_starts:
                    we = ws + BLINK_WINDOW_SEC
                    w_blinks = [d for t, d in blink_events if ws <= t < we]
                    rate = len(w_blinks) / (BLINK_WINDOW_SEC / 60.0)
                    mean_dur = np.mean(w_blinks) if w_blinks else 0.0
                    # Get lat/lon for this window center
                    wmid = (ws + we) / 2.0
                    widx = np.argmin(np.abs(eyl_ts - wmid))
                    win_data.append({
                        "window": ws,
                        "blink_rate": rate,
                        "blink_duration": mean_dur,
                        "blink_count": len(w_blinks),
                        "lat": eyl_lats[widx],
                        "lon": eyl_lons[widx],
                    })
                win_blink = pd.DataFrame(win_data)
                wlats = win_blink["lat"].values
                wlons = win_blink["lon"].values
                wdists = [0.0]
                for i in range(1, len(wlats)):
                    wdists.append(wdists[-1] + haversine(wlats[i-1], wlons[i-1], wlats[i], wlons[i]))
                win_blink["cum_dist_km"] = np.array(wdists) / 1000.0
                all_data_dict[tp]["blink"][drive_name] = win_blink
                total_blinks = len(blink_events)
                drive_min = (end_s - start_s) / 60.0
                print(f"  Blinks: {total_blinks} detected ({total_blinks/drive_min:.1f}/min), "
                      f"{len(win_blink)} windows mapped")

        # ── EEG (from merged CSV if columns exist) ──
        eeg_cols = [col for col, _ in EEG_METRICS if col in df.columns]
        if eeg_cols:
            # Check if there's actual EEG data (not all NaN)
            eeg_data_mask = df[eeg_cols[0]].notna()
            if eeg_data_mask.any():
                eeg_rows = df[eeg_data_mask].copy()
                eeg_rows["ts_sec"] = eeg_rows["Timestamp"] / 1000.0
                eeg_win = eeg_rows[["ts_sec", "Latitude", "Longitude"] + eeg_cols].copy()
                eeg_win.rename(columns={"ts_sec": "window", "Latitude": "lat", "Longitude": "lon"}, inplace=True)
                wlats = eeg_win["lat"].values
                wlons = eeg_win["lon"].values
                wdists = [0.0]
                for i in range(1, len(wlats)):
                    wdists.append(wdists[-1] + haversine(wlats[i-1], wlons[i-1], wlats[i], wlons[i]))
                eeg_win["cum_dist_km"] = np.array(wdists) / 1000.0
                all_data_dict[tp]["eeg"][drive_name] = eeg_win
                print(f"  EEG: {len(eeg_win)} rows mapped")


# ══════════════════════════════════════════════════════════════════════════
# Auto-discover CSV files for all TPs
# ══════════════════════════════════════════════════════════════════════════
AOI_COL = "ET_EstimatedAllGazeIntersections_1_ObjectIndex"
PUPIL_COL = "ET_PupilDiameter"
EYELID_COL = "ET_EyelidOpening"
SAMPLE_RATE_HZ = 60.0
WINDOW_SEC = 0.5        # aggregation window for VC / AoI / Pupil (2 Hz)
BLINK_MIN_MS = 50       # minimum blink duration to count as real
BLINK_MAX_MS = 1000     # maximum blink duration (longer = prolonged closure)
BLINK_WINDOW_SEC = 10   # window size for blink rate aggregation

# -- EEG metric files (separate CSVs, currently only TP100) --
EEG_METRICS = [
    ("mental_workload", "Mental Workload"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
    ("motion_sickness", "Motion Sickness"),
    ("relaxation", "Relaxation"),
]

EEG_COLORSCALE = [
    [0.0,  "rgb(49, 54, 149)"],
    [0.25, "rgb(69, 117, 180)"],
    [0.5,  "rgb(255, 255, 191)"],
    [0.75, "rgb(244, 109, 67)"],
    [1.0,  "rgb(165, 0, 38)"],
]

# Mental workload: red starts earlier so 0.3-0.4 spikes are visible
EEG_COLORSCALE_MW = [
    [0.0,  "rgb(49, 54, 149)"],
    [0.15, "rgb(69, 117, 180)"],
    [0.25, "rgb(255, 255, 191)"],
    [0.4,  "rgb(244, 109, 67)"],
    [0.55, "rgb(165, 0, 38)"],
    [1.0,  "rgb(100, 0, 20)"],
]

# TP100 EEG drive configs (hardcoded base_time + drive windows)
eeg_drive_configs = {
    "TP100": {
        "CMS Drive 1": {
            "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (1st 2hr).csv"),
            "base_time": datetime(2026, 2, 25, 15, 11, 33),
            "start_drive": 870, "end_drive": 5890,
        },
        "CMS Drive 2": {
            "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
            "base_time": datetime(2026, 2, 25, 17, 24, 45),
            "start_drive": 560, "end_drive": 6460,
        },
        "Mirror Drive 1": {
            "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (1st 2hr).csv"),
            "base_time": datetime(2026, 2, 26, 16, 0, 16),
            "start_drive": 440, "end_drive": 6500,
        },
        "Mirror Drive 2": {
            "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
            "base_time": datetime(2026, 2, 26, 18, 6, 8),
            "start_drive": 310, "end_drive": 5900,
        },
    },
}

drive_configs = []  # list of dicts

# CMS
cms_dir = os.path.join(base_dir, "CMS")
for f in sorted(glob.glob(os.path.join(cms_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    tp = fname.split("-")[0].split("_")[0]  # TP1, TP2, TP100 etc
    drive_num = "1" if "drive1" in fname.lower() else "2"
    gps_file = find_gps_file(tp, "CMS", base_dir)
    if gps_file is None:
        print(f"  WARNING: No GPS file for {tp} CMS - skipping {fname}")
        continue
    drive_configs.append({
        "tp": tp, "condition": "CMS", "drive": drive_num,
        "drive_name": f"CMS Drive {drive_num}",
        "csv_path": f, "gps_path": gps_file,
    })

# Mirror
mirror_dir = os.path.join(base_dir, "Optical")
for f in sorted(glob.glob(os.path.join(mirror_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    gps_file = find_gps_file(tp, "Mirror", base_dir)
    if gps_file is None:
        print(f"  WARNING: No GPS file for {tp} Mirror - skipping {fname}")
        continue
    drive_configs.append({
        "tp": tp, "condition": "Mirror", "drive": drive_num,
        "drive_name": f"Mirror Drive {drive_num}",
        "csv_path": f, "gps_path": gps_file,
    })

# Get sorted list of unique TPs
# All TPs loaded from merged CSVs
drive_configs = []  # skip raw CSV loading entirely

# TPs to load from merged CSVs
merged_tps = [f"TP{i}" for i in range(1, 11)] + ["TP99", "TP100"]

all_tps_raw = sorted(set(d["tp"] for d in drive_configs),
                     key=lambda x: int(re.sub(r'\D', '', x)))
all_tps = sorted(set(all_tps_raw + merged_tps),
                 key=lambda x: int(re.sub(r'\D', '', x)))
print(f"Found {len(drive_configs)} raw CSV files + {len(merged_tps)} merged TPs = {all_tps}")

# ══════════════════════════════════════════════════════════════════════════
# Process each drive
# ══════════════════════════════════════════════════════════════════════════
# all_data[tp][metric][drive_name] = DataFrame
all_data = {tp: {"vc": {}, "aoi": {}, "pupil": {}, "blink": {}, "eeg": {}} for tp in all_tps}
skipped = []

for cfg in drive_configs:
    tp = cfg["tp"]
    label = f"{tp} {cfg['drive_name']}"
    print(f"\n--- {label} ---")
    print(f"  File: {os.path.basename(cfg['csv_path'])}")

    # Header row
    header_row = find_header_row(cfg["csv_path"])

    # Base time from metadata
    try:
        base_time = extract_base_time(cfg["csv_path"])
    except ValueError as e:
        print(f"  WARNING: {e} - SKIPPING")
        skipped.append(label)
        continue
    print(f"  Recording start: {base_time}")

    # START_DRIVE / END_DRIVE
    start_s, end_s = find_drive_markers(cfg["csv_path"], header_row)
    if start_s is None or end_s is None:
        print(f"  WARNING: Missing START_DRIVE ({start_s}) or END_DRIVE ({end_s}) - SKIPPING")
        skipped.append(label)
        continue
    print(f"  Drive window: {start_s:.0f}s - {end_s:.0f}s ({(end_s-start_s)/60:.1f} min)")

    # Load GPS
    gps = load_gps(cfg["gps_path"])

    # Load raw EEG/ET data -- only needed columns
    needed_cols = ["Timestamp"]
    df_check = pd.read_csv(cfg["csv_path"], skiprows=header_row, nrows=1, low_memory=False)
    has_vc = "VehicleCount" in df_check.columns
    has_aoi = AOI_COL in df_check.columns
    has_pupil = PUPIL_COL in df_check.columns
    has_eyelid = EYELID_COL in df_check.columns
    if has_vc:
        needed_cols.append("VehicleCount")
    if has_aoi:
        needed_cols.append(AOI_COL)
    if has_pupil:
        needed_cols.append(PUPIL_COL)
    if has_eyelid:
        needed_cols.append(EYELID_COL)

    raw = pd.read_csv(cfg["csv_path"], skiprows=header_row, low_memory=False,
                      usecols=needed_cols)
    raw["ts_sec"] = raw["Timestamp"] / 1000.0

    drive_name = cfg["drive_name"]

    # ── VehicleCount ──
    if has_vc:
        vc = raw[raw["VehicleCount"].notna()][["ts_sec", "VehicleCount"]].copy()
        vc = vc[(vc["ts_sec"] >= start_s) & (vc["ts_sec"] <= end_s)].copy()
        if len(vc) > 0:
            vc["window"] = (vc["ts_sec"] // WINDOW_SEC) * WINDOW_SEC
            win_vc = vc.groupby("window")["VehicleCount"].mean().reset_index()
            win_vc.columns = ["window", "vehicle_count"]
            aligned = align_to_gps(win_vc, gps, base_time)
            if aligned is not None:
                all_data[tp]["vc"][drive_name] = aligned
                print(f"  VehicleCount: {len(aligned)} windows mapped")

    # ── AoI ──
    if has_aoi:
        aoi = raw[raw[AOI_COL].notna()][["ts_sec", AOI_COL]].copy()
        aoi = aoi[(aoi["ts_sec"] >= start_s) & (aoi["ts_sec"] <= end_s)].copy()
        if len(aoi) > 0:
            aoi["window"] = (aoi["ts_sec"] // WINDOW_SEC) * WINDOW_SEC
            win_aoi = aoi.groupby("window")[AOI_COL].agg(
                lambda x: x.value_counts().index[0]
            ).reset_index()
            win_aoi.columns = ["window", "dominant_aoi"]
            aligned = align_to_gps(win_aoi, gps, base_time)
            if aligned is not None:
                all_data[tp]["aoi"][drive_name] = aligned
                print(f"  AoI: {len(aligned)} windows mapped")

    # ── Pupil Diameter ──
    if has_pupil:
        pup = raw[raw[PUPIL_COL].notna()][["ts_sec", PUPIL_COL]].copy()
        pup = pup[(pup["ts_sec"] >= start_s) & (pup["ts_sec"] <= end_s)].copy()
        # Filter blink/tracking-loss artifacts (<1mm) and implausible (>8mm)
        # Values are in metres here, so thresholds are 0.001 and 0.008
        pup = pup[(pup[PUPIL_COL] >= 0.001) & (pup[PUPIL_COL] <= 0.008)].copy()
        if len(pup) > 0:
            pup["window"] = (pup["ts_sec"] // WINDOW_SEC) * WINDOW_SEC
            win_pup = pup.groupby("window")[PUPIL_COL].mean().reset_index()
            win_pup.columns = ["window", "pupil_diameter"]
            win_pup["pupil_diameter"] = win_pup["pupil_diameter"] * 1000.0  # to mm
            aligned = align_to_gps(win_pup, gps, base_time)
            if aligned is not None:
                all_data[tp]["pupil"][drive_name] = aligned
                print(f"  Pupil: {len(aligned)} windows mapped")

    # ── Blink Metrics ──
    if has_eyelid:
        eyl = raw[raw[EYELID_COL].notna()][["ts_sec", EYELID_COL]].copy()
        eyl = eyl[(eyl["ts_sec"] >= start_s) & (eyl["ts_sec"] <= end_s)].copy()
        if len(eyl) > 0:
            eyl_vals = eyl[EYELID_COL].values
            eyl_ts = eyl["ts_sec"].values
            # Blink threshold = 50% of median eyelid opening
            median_opening = np.median(eyl_vals)
            blink_thresh = median_opening * 0.5

            # Detect blinks: contiguous runs below threshold
            in_blink = eyl_vals < blink_thresh
            blink_events = []  # list of (start_ts, duration_ms)
            in_b = False
            b_start_idx = 0
            for bi in range(len(in_blink)):
                if in_blink[bi] and not in_b:
                    b_start_idx = bi
                    in_b = True
                elif not in_blink[bi] and in_b:
                    dur_ms = (bi - b_start_idx) / SAMPLE_RATE_HZ * 1000.0
                    if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                        blink_events.append((eyl_ts[b_start_idx], dur_ms))
                    in_b = False

            # Aggregate per window
            win_starts = np.arange(start_s, end_s, BLINK_WINDOW_SEC)
            win_data = []
            for ws in win_starts:
                we = ws + BLINK_WINDOW_SEC
                w_blinks = [d for t, d in blink_events if ws <= t < we]
                rate = len(w_blinks) / (BLINK_WINDOW_SEC / 60.0)  # blinks/min
                mean_dur = np.mean(w_blinks) if w_blinks else 0.0
                win_data.append({
                    "window": ws,  # absolute seconds from recording start
                    "blink_rate": rate,
                    "blink_duration": mean_dur,
                    "blink_count": len(w_blinks),
                })
            win_blink = pd.DataFrame(win_data)
            aligned = align_to_gps(win_blink, gps, base_time)
            if aligned is not None:
                all_data[tp]["blink"][drive_name] = aligned
                total_blinks = sum(1 for _ in blink_events)
                drive_min = (end_s - start_s) / 60.0
                print(f"  Blinks: {total_blinks} detected ({total_blinks/drive_min:.1f}/min), "
                      f"{len(aligned)} windows mapped")

if skipped:
    print(f"\nSkipped: {skipped}")

# ══════════════════════════════════════════════════════════════════════════
# Load TPs from merged CSVs
# ══════════════════════════════════════════════════════════════════════════
print("\n=== Loading data from merged CSVs ===")
for tp in merged_tps:
    load_tp_from_merged(tp, all_data)

# -- Load EEG data (separate CSV files) --
print("\n=== Loading EEG data ===")
for tp in all_tps:
    if tp not in eeg_drive_configs:
        continue
    for dn, ecfg in eeg_drive_configs[tp].items():
        eeg_file = ecfg["eeg_file"]
        if not os.path.exists(eeg_file):
            print(f"  WARNING: {eeg_file} not found - skipping")
            continue
        eeg_bt = ecfg["base_time"]
        eeg_df = pd.read_csv(eeg_file)
        eeg_df = eeg_df[(eeg_df["window"] >= ecfg["start_drive"]) &
                        (eeg_df["window"] <= ecfg["end_drive"])].copy()
        if len(eeg_df) == 0:
            continue

        # Find GPS file for this drive
        condition = "CMS" if "CMS" in dn else "Mirror"
        gps_file = find_gps_file(tp, condition, base_dir)
        if gps_file is None:
            continue
        gps = load_gps(gps_file)

        # Align to GPS using align_to_gps (need "window" column in seconds)
        # EEG window is already in seconds from recording start
        aligned = align_to_gps(eeg_df, gps, eeg_bt)
        if aligned is not None:
            all_data[tp]["eeg"][dn] = aligned
            print(f"  {tp} {dn}: {len(aligned)} EEG windows mapped")

# Filter out TPs with no data at all
valid_tps = [tp for tp in all_tps
             if all_data[tp]["vc"] or all_data[tp]["aoi"] or all_data[tp]["pupil"]
             or all_data[tp]["blink"] or all_data[tp]["eeg"]]
print(f"\nTPs with data: {valid_tps}")

if not valid_tps:
    print("ERROR: No valid data found!")
    exit(1)

drive_order = ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]

# ══════════════════════════════════════════════════════════════════════════
# Build "Combined" TP (average of TP1-TP10)
# ══════════════════════════════════════════════════════════════════════════
combine_tps = [tp for tp in valid_tps if tp.startswith("TP") and tp not in ("TP100", "TP99")]
print(f"\n=== Building Combined from {len(combine_tps)} TPs: {combine_tps} ===")

COMBINED = "Combined"
all_data[COMBINED] = {"vc": {}, "aoi": {}, "pupil": {}, "blink": {}, "eeg": {}}

DIST_STEP_KM = 0.05  # 50m grid for interpolation

for dn in drive_order:
    # ── Collect all TPs that have data for this drive ──
    # VehicleCount
    vc_dfs = [(tp, all_data[tp]["vc"][dn]) for tp in combine_tps if dn in all_data[tp]["vc"]]
    if len(vc_dfs) >= 2:
        max_km = max(df["cum_dist_km"].max() for _, df in vc_dfs)
        grid = np.arange(0, max_km, DIST_STEP_KM)
        val_stack = []
        lat_stack = []
        lon_stack = []
        for _, df in vc_dfs:
            tp_max = df["cum_dist_km"].max()
            vals = np.interp(grid, df["cum_dist_km"].values, df["vehicle_count"].values)
            lats = np.interp(grid, df["cum_dist_km"].values, df["lat"].values)
            lons = np.interp(grid, df["cum_dist_km"].values, df["lon"].values)
            beyond = grid > tp_max
            vals[beyond] = np.nan; lats[beyond] = np.nan; lons[beyond] = np.nan
            val_stack.append(vals)
            lat_stack.append(lats)
            lon_stack.append(lons)
        combined_df = pd.DataFrame({
            "window": grid,  # placeholder
            "vehicle_count": np.nanmean(val_stack, axis=0),
            "lat": np.nanmean(lat_stack, axis=0),
            "lon": np.nanmean(lon_stack, axis=0),
            "cum_dist_km": grid,
        })
        all_data[COMBINED]["vc"][dn] = combined_df
        print(f"  {dn} VC: {len(combined_df)} points from {len(vc_dfs)} TPs")

    # Pupil
    pup_dfs = [(tp, all_data[tp]["pupil"][dn]) for tp in combine_tps if dn in all_data[tp]["pupil"]]
    if len(pup_dfs) >= 2:
        max_km = max(df["cum_dist_km"].max() for _, df in pup_dfs)
        grid = np.arange(0, max_km, DIST_STEP_KM)
        val_stack = []
        lat_stack = []
        lon_stack = []
        for _, df in pup_dfs:
            tp_max = df["cum_dist_km"].max()
            vals = np.interp(grid, df["cum_dist_km"].values, df["pupil_diameter"].values)
            lats = np.interp(grid, df["cum_dist_km"].values, df["lat"].values)
            lons = np.interp(grid, df["cum_dist_km"].values, df["lon"].values)
            beyond = grid > tp_max
            vals[beyond] = np.nan; lats[beyond] = np.nan; lons[beyond] = np.nan
            val_stack.append(vals)
            lat_stack.append(lats)
            lon_stack.append(lons)
        combined_df = pd.DataFrame({
            "window": grid,
            "pupil_diameter": np.nanmean(val_stack, axis=0),
            "lat": np.nanmean(lat_stack, axis=0),
            "lon": np.nanmean(lon_stack, axis=0),
            "cum_dist_km": grid,
        })
        all_data[COMBINED]["pupil"][dn] = combined_df
        print(f"  {dn} Pupil: {len(combined_df)} points from {len(pup_dfs)} TPs")

    # Blink rate — exclude TP4 (implausible 9.4x within-participant variability, tracking artifact)
    blink_combine_tps = [tp for tp in combine_tps if tp != "TP4"]
    blink_dfs = [(tp, all_data[tp]["blink"][dn]) for tp in blink_combine_tps if dn in all_data[tp]["blink"]]
    if len(blink_dfs) >= 2:
        max_km = max(df["cum_dist_km"].max() for _, df in blink_dfs)
        grid = np.arange(0, max_km, DIST_STEP_KM)
        rate_stack = []
        lat_stack = []
        lon_stack = []
        for _, df in blink_dfs:
            tp_max = df["cum_dist_km"].max()
            rates = np.interp(grid, df["cum_dist_km"].values, df["blink_rate"].values)
            lats = np.interp(grid, df["cum_dist_km"].values, df["lat"].values)
            lons = np.interp(grid, df["cum_dist_km"].values, df["lon"].values)
            beyond = grid > tp_max
            rates[beyond] = np.nan; lats[beyond] = np.nan; lons[beyond] = np.nan
            rate_stack.append(rates)
            lat_stack.append(lats)
            lon_stack.append(lons)
        combined_df = pd.DataFrame({
            "window": grid,
            "blink_rate": np.nanmean(rate_stack, axis=0),
            "blink_duration": 0.0,
            "blink_count": 0,
            "lat": np.nanmean(lat_stack, axis=0),
            "lon": np.nanmean(lon_stack, axis=0),
            "cum_dist_km": grid,
        })
        all_data[COMBINED]["blink"][dn] = combined_df
        print(f"  {dn} Blink: {len(combined_df)} points from {len(blink_dfs)} TPs")

    # AoI — average per-TP fractional mirror% across TPs on common distance grid
    aoi_dfs = [(tp, all_data[tp]["aoi"][dn]) for tp in combine_tps if dn in all_data[tp]["aoi"]]
    if len(aoi_dfs) >= 2:
        max_km = max(df["cum_dist_km"].max() for _, df in aoi_dfs)
        grid = np.arange(0, max_km, DIST_STEP_KM)
        mirror_stack = []
        left_stack = []
        right_stack = []
        lat_stack = []
        lon_stack = []
        for tp, df in aoi_dfs:
            tp_max = df["cum_dist_km"].max()
            m = np.interp(grid, df["cum_dist_km"].values, df["mirror_pct"].values)
            l = np.interp(grid, df["cum_dist_km"].values, df["left_pct"].values)
            r = np.interp(grid, df["cum_dist_km"].values, df["right_pct"].values)
            la = np.interp(grid, df["cum_dist_km"].values, df["lat"].values)
            lo = np.interp(grid, df["cum_dist_km"].values, df["lon"].values)
            beyond = grid > tp_max
            m[beyond] = np.nan; l[beyond] = np.nan; r[beyond] = np.nan
            la[beyond] = np.nan; lo[beyond] = np.nan
            mirror_stack.append(m)
            left_stack.append(l)
            right_stack.append(r)
            lat_stack.append(la)
            lon_stack.append(lo)
        combined_df = pd.DataFrame({
            "cum_dist_km": grid,
            "mirror_pct": np.nanmean(mirror_stack, axis=0),
            "left_pct": np.nanmean(left_stack, axis=0),
            "right_pct": np.nanmean(right_stack, axis=0),
            "lat": np.nanmean(lat_stack, axis=0),
            "lon": np.nanmean(lon_stack, axis=0),
        })
        all_data[COMBINED]["aoi"][dn] = combined_df
        print(f"  {dn} AoI (mirror%): {len(combined_df)} grid pts from {len(aoi_dfs)} TPs, "
              f"mean mirror={combined_df['mirror_pct'].mean():.1f}%, "
              f"max={combined_df['mirror_pct'].max():.0f}%")

valid_tps.append(COMBINED)
print(f"\nTPs with data (incl Combined): {valid_tps}")

default_tp = valid_tps[0]

# ══════════════════════════════════════════════════════════════════════════
# Compute global ranges for colorscales (across ALL TPs)
# ══════════════════════════════════════════════════════════════════════════
all_vc_vals = []
all_pup_vals = []
all_blink_rate_vals = []
all_blink_dur_vals = []
for tp in valid_tps:
    for df in all_data[tp]["vc"].values():
        all_vc_vals.extend(df["vehicle_count"].values)
    for df in all_data[tp]["pupil"].values():
        all_pup_vals.extend(df["pupil_diameter"].values)
    for df in all_data[tp]["blink"].values():
        all_blink_rate_vals.extend(df["blink_rate"].values)
        all_blink_dur_vals.extend(df[df["blink_duration"] > 0]["blink_duration"].values)

global_max_vc = max(all_vc_vals) if all_vc_vals else 1
if global_max_vc == 0:
    global_max_vc = 1

global_min_pup = min(all_pup_vals) if all_pup_vals else 0
global_max_pup = max(all_pup_vals) if all_pup_vals else 1

# Fixed cmax=40/min for blink rate (gives room for red zone above 30)
global_max_blink_rate = 40.0
global_max_blink_dur = float(np.percentile(all_blink_dur_vals, 95)) if all_blink_dur_vals else 200

print(f"\nGlobal VehicleCount max: {global_max_vc}")
print(f"Global Pupil diameter range: {global_min_pup:.2f} - {global_max_pup:.2f} mm")
print(f"Global Blink rate max: {global_max_blink_rate:.1f} /min")
print(f"Global Blink duration max: {global_max_blink_dur:.1f} ms")

# Colorscales
g = 1.0 / global_max_vc
y = 4.0 / global_max_vc
mid_or = (y + 1.0) * 0.4 + y * 0.6
mid_r  = (y + 1.0) * 0.7 + y * 0.3
vc_colorscale = [
    [0.0,    "rgb(211, 211, 211)"],
    [g,      "rgb(76, 175, 80)"],
    [y,      "rgb(255, 235, 59)"],
    [mid_or, "rgb(255, 152, 0)"],
    [mid_r,  "rgb(244, 67, 54)"],
    [1.0,    "rgb(183, 28, 28)"],
]

# Pupil diameter: fixed 1.5-9mm range
# Blue (1.5-2.5mm constricted) -> Green (3-4.5mm baseline) -> Red (~5mm+ dilated/arousal)
# Scale: 0.0=1.5mm, 0.13=2.5mm, 0.20=3mm, 0.40=4.5mm, 0.47=5mm, 1.0=9mm
pupil_colorscale = [
    [0.0,   "rgb(41, 98, 255)"],     # 1.5mm - constricted
    [0.13,  "rgb(41, 98, 255)"],     # 2.5mm
    [0.20,  "rgb(76, 175, 80)"],     # 3mm - baseline start
    [0.40,  "rgb(76, 175, 80)"],     # 4.5mm - baseline end
    [0.47,  "rgb(244, 67, 54)"],     # 5mm - dilated (full red)
    [1.0,   "rgb(244, 67, 54)"],     # 9mm - max dilation
]
PUPIL_CMIN = 1.5
PUPIL_CMAX = 9.0

# Blink rate (cmax=40/min): smooth gradient across 3 physiological zones
# Blue (<10 engaged) -> Green (15-20 baseline) -> Orange/Red (>25 fatigue)
blink_rate_colorscale = [
    [0.000, "rgb(41, 98, 255)"],    # 0/min  blue
    [0.250, "rgb(41, 98, 255)"],    # 10/min blue plateau
    [0.375, "rgb(76, 175, 80)"],    # 15/min green
    [0.500, "rgb(76, 175, 80)"],    # 20/min green plateau
    [0.625, "rgb(255, 152, 0)"],    # 25/min orange
    [1.000, "rgb(244, 67, 54)"],    # 40/min red
]

# Blink duration: green (short) -> yellow -> red (long)
blink_dur_colorscale = [
    [0.0,  "rgb(76, 175, 80)"],
    [0.3,  "rgb(255, 235, 59)"],
    [0.6,  "rgb(255, 152, 0)"],
    [1.0,  "rgb(183, 28, 28)"],
]

# Collect all lat/lon for map centering
all_lats = []
all_lons = []
for tp in valid_tps:
    for metric in ["vc", "aoi", "pupil", "blink", "eeg"]:
        for df in all_data[tp][metric].values():
            all_lats.extend(df["lat"].values)
            all_lons.extend(df["lon"].values)
center_lat = np.mean(all_lats) if all_lats else 57.7
center_lon = np.mean(all_lons) if all_lons else 12.0

# ══════════════════════════════════════════════════════════════════════════
# Build figures with per-TP trace visibility
# ══════════════════════════════════════════════════════════════════════════
# tp_trace_map[fig_idx] = { tp: [trace_indices] }
tp_trace_map = {0: {}, 1: {}, 2: {}, 3: {}, 4: {}}

drive_order = ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]

# ── TAB 1: Vehicle Count ──
print("\n=== Building Vehicle Count map ===")
fig_vc = go.Figure()

# Persistent colorbar (always visible)
fig_vc.add_trace(go.Scattermapbox(
    lat=[center_lat], lon=[center_lon],
    mode="markers",
    marker=dict(size=0, opacity=0, color=[0.5],
                colorscale=vc_colorscale, cmin=0, cmax=global_max_vc,
                colorbar=dict(title=dict(text="Vehicle Count"), x=1.02, len=0.9, thickness=15),
                showscale=True),
    showlegend=False, hoverinfo="skip",
))
trace_idx_vc = 1  # colorbar is trace 0

for tp in valid_tps:
    tp_trace_map[0][tp] = []
    is_default = (tp == default_tp)

    for dn in drive_order:
        if dn not in all_data[tp]["vc"]:
            continue
        df = all_data[tp]["vc"][dn]
        vals = df["vehicle_count"].values
        fig_vc.add_trace(go.Scattermapbox(
            lat=df["lat"].values, lon=df["lon"].values,
            mode="markers+lines",
            marker=dict(size=8, color=vals, colorscale=vc_colorscale,
                        cmin=0, cmax=global_max_vc, showscale=False),
            line=dict(width=2, color="rgb(211, 211, 211)"),
            name=dn,
            text=[f"{dn}<br>VC:{v:.0f} | {d:.1f}km"
                  for v, d in zip(vals, df["cum_dist_km"].values)],
            hoverinfo="text",
            visible=is_default,
            legendgroup=dn,
        ))
        tp_trace_map[0][tp].append(trace_idx_vc)
        trace_idx_vc += 1


# ── Persistent distance markers for Vehicle Count (always visible) ──
ref_df_vc = None
for tp in valid_tps:
    for candidate in ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]:
        if candidate in all_data[tp]["vc"]:
            ref_df_vc = all_data[tp]["vc"][candidate]
            break
    if ref_df_vc is not None:
        break
if ref_df_vc is not None:
    dist = ref_df_vc["cum_dist_km"].values
    max_km = int(dist[-1])
    km_marks = list(range(5, max_km + 1, 5))
    mk_lats, mk_lons, mk_texts = [], [], []
    for km in km_marks:
        idx = np.argmin(np.abs(dist - km))
        mk_lats.append(ref_df_vc["lat"].values[idx])
        mk_lons.append(ref_df_vc["lon"].values[idx])
        mk_texts.append(f"{km} km")
    fig_vc.add_trace(go.Scattermapbox(
        lat=mk_lats, lon=mk_lons, mode="markers+text",
        marker=dict(size=10, color="black", symbol="circle"),
        text=mk_texts, textposition="top right",
        textfont=dict(size=11, color="black"),
        name="Distance (km)", hoverinfo="text", showlegend=True,
    ))

fig_vc.update_layout(
    title=dict(text="Vehicle Count", font=dict(size=20)),
    mapbox=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=9),
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                groupclick="toggleitem"),
    width=1600, height=1000, margin=dict(l=0, r=100, t=50, b=0),
)

# ── TAB 2: AoI Dominant Gaze ──
print("=== Building AoI Gaze map ===")
fig_aoi = go.Figure()

# Colorscale shared across all traces
mirror_pct_colorscale = [
    [0.000, "rgb(211, 211, 211)"],  # 0%  - grey
    [0.100, "rgb(211, 211, 211)"],  # 4%  - grey (plateau end)
    [0.150, "rgb(255, 235, 59)"],   # 6%  - yellow
    [0.250, "rgb(255, 152, 0)"],    # 10% - orange
    [0.500, "rgb(244, 67, 54)"],    # 20% - red
    [1.000, "rgb(139, 0, 0)"],      # 40% - dark red
]

# ── Trace 0: Persistent colorbar (dummy, always visible) ──
fig_aoi.add_trace(go.Scattermapbox(
    lat=[center_lat], lon=[center_lon],
    mode="markers",
    marker=dict(size=0, opacity=0, color=[20],
                colorscale=mirror_pct_colorscale, cmin=0, cmax=40,
                colorbar=dict(title=dict(text="Mirror glance %<br><span style='font-size:10px'>% samples<br>hitting mirror AoIs</span>"),
                              x=1.02, len=0.9, thickness=15),
                showscale=True),
    showlegend=False, hoverinfo="skip",
))

trace_idx_aoi = 1  # per-TP data traces start here (colorbar at 0)

for tp in valid_tps:
    tp_trace_map[1][tp] = []
    is_default = (tp == default_tp)

    for dn in drive_order:
        if dn not in all_data[tp]["aoi"]:
            continue
        df = all_data[tp]["aoi"][dn]
        lats = df["lat"].values
        lons = df["lon"].values
        dists = df["cum_dist_km"].values
        pct = df["mirror_pct"].values
        lpct = df["left_pct"].values
        rpct = df["right_pct"].values
        fig_aoi.add_trace(go.Scattermapbox(
            lat=lats, lon=lons,
            mode="markers+lines",
            marker=dict(size=8, color=pct, colorscale=mirror_pct_colorscale,
                        cmin=0, cmax=40, showscale=False),
            line=dict(width=2, color="rgb(211, 211, 211)"),
            name=dn,
            text=[f"{dn}<br>Mirror: {p:.0f}% (L:{l:.0f}% R:{r:.0f}%) | {d:.1f}km"
                  for p, l, r, d in zip(pct, lpct, rpct, dists)],
            hoverinfo="text",
            visible=is_default,
            legendgroup=dn,
        ))
        tp_trace_map[1][tp].append(trace_idx_aoi)
        trace_idx_aoi += 1

# ── Final trace: Persistent distance markers (drawn LAST so they render on top, legend at bottom) ──
ref_df_global = None
for tp in valid_tps:
    for candidate in ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]:
        if candidate in all_data[tp]["aoi"]:
            ref_df_global = all_data[tp]["aoi"][candidate]
            break
    if ref_df_global is not None:
        break

if ref_df_global is not None:
    dist = ref_df_global["cum_dist_km"].values
    max_km = int(dist[-1])
    km_marks = list(range(5, max_km + 1, 5))
    mk_lats, mk_lons, mk_texts = [], [], []
    for km in km_marks:
        idx = np.argmin(np.abs(dist - km))
        mk_lats.append(ref_df_global["lat"].values[idx])
        mk_lons.append(ref_df_global["lon"].values[idx])
        mk_texts.append(f"{km} km")
    fig_aoi.add_trace(go.Scattermapbox(
        lat=mk_lats, lon=mk_lons, mode="markers+text",
        marker=dict(size=10, color="black", symbol="circle"),
        text=mk_texts, textposition="top right",
        textfont=dict(size=11, color="black"),
        name="Distance (km)", hoverinfo="text", showlegend=True,
    ))
else:
    fig_aoi.add_trace(go.Scattermapbox(lat=[], lon=[], showlegend=False, hoverinfo="skip"))

fig_aoi.update_layout(
    title=dict(text="Dominant Area of Interest (AoI)", font=dict(size=20)),
    mapbox=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=9),
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                groupclick="toggleitem"),
    width=1600, height=1000, margin=dict(l=0, r=100, t=50, b=0),
)

# ── TAB 3: Pupil Diameter ──
print("=== Building Pupil Diameter map ===")
fig_pup = go.Figure()

# Persistent colorbar
fig_pup.add_trace(go.Scattermapbox(
    lat=[center_lat], lon=[center_lon],
    mode="markers",
    marker=dict(size=0, opacity=0, color=[0.5],
                colorscale=pupil_colorscale, cmin=PUPIL_CMIN, cmax=PUPIL_CMAX,
                colorbar=dict(title=dict(text="Pupil (mm)<br><span style='font-size:10px'>Blue &lt;3 constricted<br>Green 3-4.5 baseline<br>Red ≥5 dilated</span>"), x=1.02, len=0.9, thickness=15),
                showscale=True),
    showlegend=False, hoverinfo="skip",
))
trace_idx_pup = 1

for tp in valid_tps:
    tp_trace_map[2][tp] = []
    is_default = (tp == default_tp)

    for dn in drive_order:
        if dn not in all_data[tp]["pupil"]:
            continue
        df = all_data[tp]["pupil"][dn]
        vals = df["pupil_diameter"].values
        fig_pup.add_trace(go.Scattermapbox(
            lat=df["lat"].values, lon=df["lon"].values,
            mode="markers+lines",
            marker=dict(size=8, color=vals, colorscale=pupil_colorscale,
                        cmin=PUPIL_CMIN, cmax=PUPIL_CMAX, showscale=False),
            line=dict(width=2, color="rgb(211, 211, 211)"),
            name=dn,
            text=[f"{dn}<br>Pupil:{v:.1f}mm | {d:.1f}km"
                  for v, d in zip(vals, df["cum_dist_km"].values)],
            hoverinfo="text",
            visible=is_default,
            legendgroup=dn,
        ))
        tp_trace_map[2][tp].append(trace_idx_pup)
        trace_idx_pup += 1


# ── Persistent distance markers for Pupil (always visible) ──
ref_df_pup = None
for tp in valid_tps:
    for candidate in ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]:
        if candidate in all_data[tp]["pupil"]:
            ref_df_pup = all_data[tp]["pupil"][candidate]
            break
    if ref_df_pup is not None:
        break
if ref_df_pup is not None:
    dist = ref_df_pup["cum_dist_km"].values
    max_km = int(dist[-1])
    km_marks = list(range(5, max_km + 1, 5))
    mk_lats, mk_lons, mk_texts = [], [], []
    for km in km_marks:
        idx = np.argmin(np.abs(dist - km))
        mk_lats.append(ref_df_pup["lat"].values[idx])
        mk_lons.append(ref_df_pup["lon"].values[idx])
        mk_texts.append(f"{km} km")
    fig_pup.add_trace(go.Scattermapbox(
        lat=mk_lats, lon=mk_lons, mode="markers+text",
        marker=dict(size=10, color="black", symbol="circle"),
        text=mk_texts, textposition="top right",
        textfont=dict(size=11, color="black"),
        name="Distance (km)", hoverinfo="text", showlegend=True,
    ))

fig_pup.update_layout(
    title=dict(text="Pupil Diameter", font=dict(size=20)),
    mapbox=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=9),
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                groupclick="toggleitem"),
    width=1600, height=1000, margin=dict(l=0, r=100, t=50, b=0),
)

# ── TAB 4: Blink Metrics (dual subplot: rate + duration) ──
print("=== Building Blink Metrics map ===")
fig_blink = go.Figure()

# Two colorbars: blink rate + blink duration
# Single colorbar for blink rate
fig_blink.add_trace(go.Scattermapbox(
    lat=[center_lat], lon=[center_lon],
    mode="markers",
    marker=dict(size=0, opacity=0, color=[0.5],
                colorscale=blink_rate_colorscale, cmin=0, cmax=global_max_blink_rate,
                colorbar=dict(title=dict(text="Blinks/min<br><span style='font-size:10px'>Blue &lt;10<br>Green 15-20 (baseline)<br>Orange/Red &gt;25</span>"),
                              x=1.02, len=0.9, thickness=15),
                showscale=True),
    showlegend=False, hoverinfo="skip",
))
trace_idx_blink = 1  # colorbar is trace 0

for tp in valid_tps:
    tp_trace_map[3][tp] = []
    is_default = (tp == default_tp)

    for dn in drive_order:
        if dn not in all_data[tp]["blink"]:
            continue
        df = all_data[tp]["blink"][dn]
        rates = df["blink_rate"].values
        dists = df["cum_dist_km"].values
        counts = df["blink_count"].values

        # Blink rate trace (colored by rate), each drive togglable via legend
        fig_blink.add_trace(go.Scattermapbox(
            lat=df["lat"].values, lon=df["lon"].values,
            mode="markers+lines",
            marker=dict(size=9, color=rates, colorscale=blink_rate_colorscale,
                        cmin=0, cmax=global_max_blink_rate, showscale=False),
            line=dict(width=2, color="rgb(211, 211, 211)"),
            name=dn,
            text=[f"{dn}<br>Blink:{r:.0f}/min | {dist:.1f}km"
                  for r, dist in zip(rates, dists)],
            hoverinfo="text",
            visible=is_default,
            legendgroup=dn,   # group by drive name so toggling works per drive
        ))
        tp_trace_map[3][tp].append(trace_idx_blink)
        trace_idx_blink += 1


# ── Persistent distance markers for Blink (always visible) ──
ref_df_blink = None
for tp in valid_tps:
    for candidate in ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]:
        if candidate in all_data[tp]["blink"]:
            ref_df_blink = all_data[tp]["blink"][candidate]
            break
    if ref_df_blink is not None:
        break
if ref_df_blink is not None:
    dist = ref_df_blink["cum_dist_km"].values
    max_km = int(dist[-1])
    km_marks = list(range(5, max_km + 1, 5))
    mk_lats, mk_lons, mk_texts = [], [], []
    for km in km_marks:
        idx = np.argmin(np.abs(dist - km))
        mk_lats.append(ref_df_blink["lat"].values[idx])
        mk_lons.append(ref_df_blink["lon"].values[idx])
        mk_texts.append(f"{km} km")
    fig_blink.add_trace(go.Scattermapbox(
        lat=mk_lats, lon=mk_lons, mode="markers+text",
        marker=dict(size=10, color="black", symbol="circle"),
        text=mk_texts, textposition="top right",
        textfont=dict(size=11, color="black"),
        name="Distance (km)", hoverinfo="text", showlegend=True,
    ))

fig_blink.update_layout(
    title=dict(text="Blink Rate", font=dict(size=20)),
    mapbox=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=9),
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                groupclick="toggleitem"),
    width=1600, height=1000, margin=dict(l=0, r=100, t=50, b=0),
)

# ── TAB 5: EEG Metrics ──
print("=== Building EEG Metrics map ===")
fig_eeg = go.Figure()

# Persistent colorbar (0-1 scale, starts with MW colorscale as default)
fig_eeg.add_trace(go.Scattermapbox(
    lat=[center_lat], lon=[center_lon],
    mode="markers",
    marker=dict(size=0, opacity=0, color=[0.5],
                colorscale=EEG_COLORSCALE_MW, cmin=0, cmax=1.0,
                colorbar=dict(title=dict(text="Mental Workload"), x=1.02, len=0.9, thickness=15),
                showscale=True),
    showlegend=False, hoverinfo="skip",
))
trace_idx_eeg = 1

# Build traces: for each TP, for each metric, for each drive
# Track which traces belong to which metric for JS toggling
eeg_metric_traces = {}  # {metric_col: [trace_indices]}
default_eeg_metric = EEG_METRICS[0][0]  # "mental_workload"

for metric_col, metric_label in EEG_METRICS:
    eeg_metric_traces[metric_col] = []

    for tp in valid_tps:
        tp_trace_map[4].setdefault(tp, [])
        is_default_tp = (tp == default_tp)

        for dn in drive_order:
            if dn not in all_data[tp]["eeg"]:
                continue
            df = all_data[tp]["eeg"][dn]
            if metric_col not in df.columns:
                continue

            vals = df[metric_col].values
            is_default_metric = (metric_col == default_eeg_metric)
            show = is_default_tp and is_default_metric
            cs = EEG_COLORSCALE_MW if metric_col == "mental_workload" else EEG_COLORSCALE

            fig_eeg.add_trace(go.Scattermapbox(
                lat=df["lat"].values, lon=df["lon"].values,
                mode="markers+lines",
                marker=dict(size=8, color=vals, colorscale=cs,
                            cmin=0, cmax=1.0, showscale=False),
                line=dict(width=2, color="rgb(211, 211, 211)"),
                name=dn,
                text=[f"{dn}<br>{metric_label}:{v:.2f} | {d:.1f}km"
                      for v, d in zip(vals, df["cum_dist_km"].values)],
                hoverinfo="text",
                visible=show,
                legendgroup=dn,
                meta={"metric": metric_col, "tp": tp},
            ))
            eeg_metric_traces[metric_col].append(trace_idx_eeg)
            tp_trace_map[4][tp].append(trace_idx_eeg)
            trace_idx_eeg += 1


# ── Persistent distance markers for EEG (always visible) ──
# Use longest available GPS track from any data source (EEG tracks may be incomplete)
ref_df_eeg = None
best_km = 0
for tp in valid_tps:
    for src in ["pupil", "blink", "aoi", "vc", "eeg"]:
        for candidate in ["CMS Drive 1", "CMS Drive 2", "Mirror Drive 1", "Mirror Drive 2"]:
            if candidate in all_data[tp].get(src, {}):
                df_cand = all_data[tp][src][candidate]
                cand_km = df_cand["cum_dist_km"].max()
                if cand_km > best_km:
                    best_km = cand_km
                    ref_df_eeg = df_cand
if ref_df_eeg is not None:
    dist = ref_df_eeg["cum_dist_km"].values
    max_km = int(dist[-1])
    km_marks = list(range(5, max_km + 1, 5))
    mk_lats, mk_lons, mk_texts = [], [], []
    for km in km_marks:
        idx = np.argmin(np.abs(dist - km))
        mk_lats.append(ref_df_eeg["lat"].values[idx])
        mk_lons.append(ref_df_eeg["lon"].values[idx])
        mk_texts.append(f"{km} km")
    fig_eeg.add_trace(go.Scattermapbox(
        lat=mk_lats, lon=mk_lons, mode="markers+text",
        marker=dict(size=10, color="black", symbol="circle"),
        text=mk_texts, textposition="top right",
        textfont=dict(size=11, color="black"),
        name="Distance (km)", hoverinfo="text", showlegend=True,
    ))

fig_eeg.update_layout(
    title=dict(text=f"EEG: {EEG_METRICS[0][1]}", font=dict(size=20)),
    mapbox=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=9),
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)", font=dict(size=12),
                groupclick="toggleitem"),
    width=1600, height=1000, margin=dict(l=0, r=100, t=50, b=0),
)

# ══════════════════════════════════════════════════════════════════════════
# Save tabbed HTML with TP selector
# ══════════════════════════════════════════════════════════════════════════
def save_tabbed_html(figures, tab_names, path, aoi_filter_info, tp_list, tp_trace_map,
                     eeg_info=None):
    chart_htmls = []
    for i, fig in enumerate(figures):
        # Only include plotly.js once (first fig), rest use "false" to skip re-bundling
        inc_js = "cdn" if i == 0 else False
        chart_htmls.append(fig.to_html(config={"scrollZoom": True}, full_html=False,
                                       include_plotlyjs=inc_js))

    # Tab buttons
    tab_buttons = ""
    tab_contents = ""
    for i, name in enumerate(tab_names):
        active = " active" if i == 0 else ""
        z = len(tab_names) - i
        tab_buttons += f'<button class="tab-btn{active}" onclick="showTab({i})">{name}</button>\n'
        tab_contents += f'<div class="tab-content" id="tab-{i}" style="z-index:{z};">{chart_htmls[i]}</div>\n'

    # TP selector dropdown
    tp_options = ""
    for tp in tp_list:
        tp_options += f'<option value="{tp}">{tp}</option>\n'

    # Build traceTPMap JS object: { figIdx: { traceIdx: "TPx", ... }, ... }
    # Convert tp_trace_map (figIdx -> {tp -> [indices]}) to (figIdx -> {index -> tp})
    trace_tp_js = {}
    for fig_idx in tp_trace_map:
        idx_to_tp = {}
        for tp, indices in tp_trace_map[fig_idx].items():
            for idx in indices:
                idx_to_tp[str(idx)] = tp
        trace_tp_js[str(fig_idx)] = idx_to_tp
    trace_tp_json = _json.dumps(trace_tp_js)

    # AoI filter buttons
    aoi_bar = ""
    aoi_script = ""
    if aoi_filter_info:
        aoi_names = aoi_filter_info["aoi_names"]
        aoi_colors = aoi_filter_info["aoi_colors"]
        btns = ""
        for lbl in aoi_names:
            col = aoi_colors.get(lbl, "rgb(128,128,128)")
            btns += (f'<button class="aoi-btn active" data-aoi="{lbl}" '
                     f'onclick="toggleAoI(this)" '
                     f'style="border-left:4px solid {col};">{lbl}</button>\n')
        aoi_bar = f"""<div class="aoi-bar" id="aoi-bar">
  <span style="font-weight:600; margin-right:8px;">Filter AoI:</span>
  <button class="aoi-ctrl-btn" onclick="showAllAoI()">Show All</button>
  <button class="aoi-ctrl-btn" onclick="hideAllAoI()">Hide All</button>
  {btns}
</div>"""
        aoi_names_json = _json.dumps(aoi_names)
        aoi_colors_json = _json.dumps(aoi_colors)
        aoi_script = f"""
var aoiNames = {aoi_names_json};
var aoiColors = {aoi_colors_json};
var aoiState = {{}};
aoiNames.forEach(function(n) {{ aoiState[n] = true; }});

function getAoIPlot() {{
  var tab1 = document.getElementById('tab-1');
  if (!tab1) return null;
  return tab1.querySelector('.plotly-graph-div');
}}

function toggleAoI(btn) {{
  var name = btn.getAttribute('data-aoi');
  aoiState[name] = !aoiState[name];
  btn.classList.toggle('active', aoiState[name]);
  applyAoIFilter();
}}

function showAllAoI() {{
  aoiNames.forEach(function(n) {{ aoiState[n] = true; }});
  document.querySelectorAll('.aoi-btn').forEach(function(b) {{ b.classList.add('active'); }});
  applyAoIFilter();
}}

function hideAllAoI() {{
  aoiNames.forEach(function(n) {{ aoiState[n] = false; }});
  document.querySelectorAll('.aoi-btn').forEach(function(b) {{ b.classList.remove('active'); }});
  applyAoIFilter();
}}

function applyAoIFilter() {{
  var plot = getAoIPlot();
  if (!plot) return;
  var data = plot.data;
  for (var i = 0; i < data.length; i++) {{
    if (!data[i].customdata || !data[i].visible) continue;
    var cd = data[i].customdata;
    // Skip Combined mirror% traces (they use colorscale, not category colors)
    if (cd[0] && cd[0][0] === '__mirror_pct__') continue;
    var opacities = [];
    var colors = [];
    for (var j = 0; j < cd.length; j++) {{
      var lbl = cd[j][0];
      var visible = aoiState[lbl];
      opacities.push(visible ? 1.0 : 0.0);
      colors.push(visible ? (aoiColors[lbl] || 'rgb(128,128,128)') : 'rgba(0,0,0,0)');
    }}
    Plotly.restyle(plot, {{
      'marker.opacity': [opacities],
      'marker.color': [colors]
    }}, [i]);
  }}
}}
"""

    # EEG metric selector
    eeg_bar = ""
    eeg_script = ""
    if eeg_info:
        eeg_metrics_list = eeg_info["metrics"]  # [(col, label), ...]
        eeg_trace_map = eeg_info["trace_map"]   # {metric_col: [trace_indices]}
        eeg_tab_idx = eeg_info["tab_idx"]        # figure index for EEG tab
        opts = ""
        for col, label in eeg_metrics_list:
            opts += f'<option value="{col}">{label}</option>\n'
        eeg_bar = f"""<div class="eeg-bar" id="eeg-bar">
  <label>EEG Metric:</label>
  <select id="eeg-select" onchange="switchEEGMetric(this.value)">
    {opts}
  </select>
</div>"""
        eeg_trace_json = _json.dumps(eeg_trace_map)
        eeg_labels_json = _json.dumps({col: label for col, label in eeg_metrics_list})
        eeg_script = f"""
var eegTraceMap = {eeg_trace_json};
var eegLabels = {eeg_labels_json};
var eegTabIdx = {eeg_tab_idx};
var currentEEGMetric = '{eeg_metrics_list[0][0]}';
var eegColorscaleDefault = {_json.dumps(EEG_COLORSCALE)};
var eegColorscaleMW = {_json.dumps(EEG_COLORSCALE_MW)};

function switchEEGMetric(metric) {{
  currentEEGMetric = metric;
  var tabDiv = document.querySelectorAll('.tab-content')[eegTabIdx];
  if (!tabDiv) return;
  var plot = tabDiv.querySelector('.plotly-graph-div');
  if (!plot || !plot.data) return;
  var currentTP = document.getElementById('tp-select').value;
  // Hide all EEG traces, then show only the selected metric + current TP
  var allIndices = [];
  var allVisible = [];
  for (var m in eegTraceMap) {{
    var indices = eegTraceMap[m];
    for (var k = 0; k < indices.length; k++) {{
      var idx = indices[k];
      allIndices.push(idx);
      var traceMeta = plot.data[idx].meta || {{}};
      var show = (m === metric) && (traceMeta.tp === currentTP);
      allVisible.push(show);
    }}
  }}
  if (allIndices.length > 0) {{
    Plotly.restyle(plot, {{'visible': allVisible}}, allIndices);
  }}
  // Update colorbar (trace 0) and title
  var cs = (metric === 'mental_workload') ? eegColorscaleMW : eegColorscaleDefault;
  Plotly.restyle(plot, {{'marker.colorscale': [cs]}}, [0]);
  Plotly.relayout(plot, {{
    'title.text': 'EEG: ' + (eegLabels[metric] || metric)
  }});
}}
"""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body {{ margin:0; display:flex; flex-direction:column; align-items:center;
         min-height:100vh; background:#f5f5f5; font-family:Arial,sans-serif; }}
  .top-bar {{ display:flex; gap:12px; align-items:center; margin-top:16px; z-index:9999;
              position:relative; }}
  .tp-selector {{ display:flex; align-items:center; gap:6px; margin-right:20px; }}
  .tp-selector label {{ font-weight:600; font-size:14px; }}
  .tp-selector select {{ padding:8px 12px; font-size:14px; border:1px solid #999;
                          border-radius:6px; background:#fff; cursor:pointer; }}
  .tab-bar {{ display:flex; gap:4px; }}
  .tab-btn {{ padding:10px 24px; font-size:15px; font-weight:600; border:none;
              border-radius:6px 6px 0 0; cursor:pointer; background:#ddd; color:#333; }}
  .tab-btn.active {{ background:#fff; color:#111; box-shadow:0 -2px 6px rgba(0,0,0,0.1); }}
  .tab-wrapper {{ position:relative; width:1600px; height:1000px; }}
  .tab-content {{ position:absolute; top:0; left:0; width:100%; height:100%;
                  background:#fff; border-radius:0 6px 6px 6px;
                  box-shadow:0 2px 8px rgba(0,0,0,0.08); }}
  .aoi-bar {{ display:none; flex-wrap:wrap; gap:4px; margin:8px 0; z-index:9999; position:relative;
              align-items:center; }}
  .aoi-btn {{ padding:5px 12px; font-size:12px; border:1px solid #bbb; border-radius:4px;
              cursor:pointer; background:#eee; color:#666; transition:all 0.15s; }}
  .aoi-btn.active {{ background:#fff; color:#111; font-weight:600; border-color:#888; }}
  .aoi-ctrl-btn {{ padding:5px 12px; font-size:12px; border:1px solid #999; border-radius:4px;
                   cursor:pointer; background:#fff; color:#333; font-weight:600; margin-right:4px; }}
  .eeg-bar {{ display:none; gap:6px; margin:8px 0; z-index:9999; position:relative;
              align-items:center; }}
  .eeg-bar label {{ font-weight:600; font-size:14px; }}
  .eeg-bar select {{ padding:8px 12px; font-size:14px; border:1px solid #999;
                     border-radius:6px; background:#fff; cursor:pointer; }}
</style>
</head><body>
<div class="top-bar">
  <div class="tp-selector">
    <label>Participant:</label>
    <select id="tp-select" onchange="switchTP(this.value)">
      {tp_options}
    </select>
  </div>
  <div class="tab-bar">
    {tab_buttons}
  </div>
</div>
{aoi_bar}
{eeg_bar}
<div class="tab-wrapper">
{tab_contents}
</div>
<script>
var traceTPMap = {trace_tp_json};

function showTab(idx) {{
  var tabs = document.querySelectorAll('.tab-content');
  tabs.forEach(function(el,i) {{
    el.style.zIndex = i===idx ? 10 : 1;
  }});
  document.querySelectorAll('.tab-btn').forEach(function(el,i) {{
    el.classList.toggle('active', i===idx);
  }});
  var bar = document.getElementById('aoi-bar');
  if (bar) bar.style.display = idx===1 ? 'flex' : 'none';
  var eegBar = document.getElementById('eeg-bar');
  if (eegBar) eegBar.style.display = idx==={len(tab_names)-1} ? 'flex' : 'none';
}}

function switchTP(tp) {{
  // For each figure (tab), show/hide traces based on selected TP
  var tabDivs = document.querySelectorAll('.tab-content');
  tabDivs.forEach(function(tabDiv, tabIdx) {{
    var plot = tabDiv.querySelector('.plotly-graph-div');
    if (!plot || !plot.data) return;
    var mapping = traceTPMap[String(tabIdx)] || {{}};
    var updates = [];
    var indices = [];
    for (var i = 0; i < plot.data.length; i++) {{
      var traceTp = mapping[String(i)];
      if (traceTp !== undefined) {{
        updates.push(traceTp === tp);
        indices.push(i);
      }}
    }}
    if (indices.length > 0) {{
      Plotly.restyle(plot, {{'visible': updates}}, indices);
    }}
  }});
  // Re-apply AoI filter for the newly visible traces
  if (typeof applyAoIFilter === 'function') {{
    setTimeout(applyAoIFilter, 100);
  }}
  // Re-apply EEG metric filter
  if (typeof switchEEGMetric === 'function' && typeof currentEEGMetric !== 'undefined') {{
    setTimeout(function() {{ switchEEGMetric(currentEEGMetric); }}, 100);
  }}
}}
{aoi_script}
{eeg_script}
</script>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# ── Save ──
save_path = os.path.join(base_dir, "gps_route_various_metrics_v3.html")
save_tabbed_html(
    figures=[fig_vc, fig_aoi, fig_pup, fig_blink, fig_eeg],
    tab_names=["Traffic data", "Gaze metrics", "Pupillometry", "Blink metrics", "EEG"],
    path=save_path,
    aoi_filter_info=None,  # v2: no category filter (mirror% only)
    tp_list=valid_tps,
    tp_trace_map=tp_trace_map,
    eeg_info={
        "metrics": EEG_METRICS,
        "trace_map": eeg_metric_traces,
        "tab_idx": 4,
    },
)
print(f"\nSaved: {save_path}")
print("Done!")
