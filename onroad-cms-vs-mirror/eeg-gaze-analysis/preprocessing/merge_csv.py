"""
Merge eye-tracking, EEG, and GPS data into condensed CSVs.
TP100 only (4 drives: CMS D1, CMS D2, Mirror D1, Mirror D2).
Rows: Drive + Reverse windows only.
EEG: forward-filled from 10s intervals to 60Hz eye-tracking rows.
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import shutil
import tempfile

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())
out_dir = os.path.join(base_dir, "merged")
os.makedirs(out_dir, exist_ok=True)

# ── Columns to extract from eye-tracking CSV ──────────────────────────────
ET_COLS = [
    "Row", "Timestamp", "Event Label",
    "ET_EstimatedIntersection_ObjectIndex",
    "ET_PupilDiameter", "ET_EyelidOpening",
    "VehicleCount",
]

EEG_METRICS = [
    "mental_workload", "relaxation", "attention",
    "vigilance", "stress", "drowsiness", "motion_sickness",
]

# ── EEG configs (TP100 only) ──────────────────────────────────────────────
EEG_CONFIGS = {
    ("TP100", "CMS", "1"): {
        "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (1st 2hr).csv"),
        "eeg_base_time": datetime(2026, 2, 25, 15, 11, 33),
    },
    ("TP100", "CMS", "2"): {
        "eeg_file": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
        "eeg_base_time": datetime(2026, 2, 25, 17, 24, 45),
    },
    ("TP100", "Mirror", "1"): {
        "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (1st 2hr).csv"),
        "eeg_base_time": datetime(2026, 2, 26, 16, 0, 16),
    },
    ("TP100", "Mirror", "2"): {
        "eeg_file": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
        "eeg_base_time": datetime(2026, 2, 26, 18, 6, 8),
    },
}


def find_gps_file(tp, condition, base_dir):
    if condition == "CMS":
        subdir = "CMS"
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


# ── Auto-discover all drives (TP1-TP10 + TP100) ─────────────────────────
drives = []

# CMS
import glob
cms_dir = os.path.join(base_dir, "CMS")
for f in sorted(glob.glob(os.path.join(cms_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    gps_path = find_gps_file(tp, "CMS", base_dir)
    eeg_key = (tp, "CMS", drive_num)
    eeg_cfg = EEG_CONFIGS.get(eeg_key)
    drives.append({
        "label": f"{tp}_CMS_drive{drive_num}",
        "csv": f, "condition": "CMS", "tp": tp, "drive": drive_num,
        "gps_path": gps_path,
        "eeg_file": eeg_cfg["eeg_file"] if eeg_cfg else None,
        "eeg_base_time": eeg_cfg["eeg_base_time"] if eeg_cfg else None,
    })

# Mirror
mirror_dir = os.path.join(base_dir, "Optical")
for f in sorted(glob.glob(os.path.join(mirror_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    gps_path = find_gps_file(tp, "Mirror", base_dir)
    eeg_key = (tp, "Mirror", drive_num)
    eeg_cfg = EEG_CONFIGS.get(eeg_key)
    drives.append({
        "label": f"{tp}_Mirror_drive{drive_num}",
        "csv": f, "condition": "Mirror", "tp": tp, "drive": drive_num,
        "gps_path": gps_path,
        "eeg_file": eeg_cfg["eeg_file"] if eeg_cfg else None,
        "eeg_base_time": eeg_cfg["eeg_base_time"] if eeg_cfg else None,
    })

print(f"Found {len(drives)} drives to process")


# ── Helper functions ──────────────────────────────────────────────────────

def find_header_row(path):
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    return 29


def extract_base_time(csv_path):
    with open(csv_path, "r") as fh:
        for line in fh:
            if line.startswith("#Recording time"):
                parts = line.split(",")
                date_str = parts[1].replace("Date: ", "").strip()
                time_part = parts[2].replace("Time: ", "").strip()
                time_local = time_part.split(".")[0]
                return datetime.strptime(f"{date_str} {time_local}", "%Y-%m-%d %H:%M:%S")
    raise ValueError(f"No #Recording time found in {csv_path}")


def find_all_markers(path, header_row):
    """Find all event marker timestamps: START/END_DRIVE and START/END_REVERSE."""
    df = pd.read_csv(path, skiprows=header_row, low_memory=False,
                     usecols=["Timestamp", "Event Label"])
    markers = {}
    for label in ["START_DRIVE", "END_DRIVE", "START_REVERSE", "END_REVERSE"]:
        rows = df[df["Event Label"].astype(str).str.contains(label, na=False)]
        if len(rows) > 0:
            markers[label] = rows["Timestamp"].values[0] / 1000.0
    return markers


def load_gps(xlsx_path):
    tmp_name = os.path.basename(xlsx_path).replace(" ", "_")
    tmp = os.path.join(tempfile.gettempdir(), f"merge_gps_{tmp_name}")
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


# ── Main processing ──────────────────────────────────────────────────────

for drv in drives:
    label = drv["label"]
    csv_path = drv["csv"]
    print(f"\n{'='*60}")
    print(f"Processing: {label}")
    print(f"  CSV: {os.path.basename(csv_path)}")

    # --- Step 1: Load eye-tracking data ---
    header_row = find_header_row(csv_path)
    base_time = extract_base_time(csv_path)
    print(f"  Recording start: {base_time}")

    markers = find_all_markers(csv_path, header_row)
    print(f"  Markers: {markers}")

    if "START_DRIVE" not in markers or "END_DRIVE" not in markers:
        print(f"  ERROR: Missing drive markers - skipping")
        continue

    # Read only needed columns
    df = pd.read_csv(csv_path, skiprows=header_row, low_memory=False, usecols=ET_COLS)
    df["ts_sec"] = df["Timestamp"] / 1000.0

    # Filter to Drive + Reverse windows
    drive_mask = (df["ts_sec"] >= markers["START_DRIVE"]) & (df["ts_sec"] <= markers["END_DRIVE"])
    reverse_mask = pd.Series(False, index=df.index)
    if "START_REVERSE" in markers and "END_REVERSE" in markers:
        reverse_mask = (df["ts_sec"] >= markers["START_REVERSE"]) & (df["ts_sec"] <= markers["END_REVERSE"])
    df = df[drive_mask | reverse_mask].copy()
    df = df.reset_index(drop=True)

    # Move VehicleCount from its own LSL rows onto nearest ET row with other data.
    # VehicleCount rows (2 Hz) are interleaved by iMotions but lack ET data.
    # Strategy: for each VC value, assign it to the closest row that has ET data
    # (ET_PupilDiameter as proxy for "has eye-tracking data"), then drop VC-only rows.
    has_et = df["ET_PupilDiameter"].notna() | df["ET_EyelidOpening"].notna()
    has_vc = df["VehicleCount"].notna()
    vc_only = has_vc & ~has_et  # rows that ONLY have VehicleCount

    if vc_only.sum() > 0:
        et_indices = df.index[has_et].values
        et_timestamps = df.loc[has_et, "ts_sec"].values
        vc_rows = df[vc_only]

        for idx, row in vc_rows.iterrows():
            # Find closest ET row by timestamp
            diffs = np.abs(et_timestamps - row["ts_sec"])
            nearest_pos = np.argmin(diffs)
            nearest_idx = et_indices[nearest_pos]
            # Only assign if the target doesn't already have a VC value
            if pd.isna(df.at[nearest_idx, "VehicleCount"]):
                df.at[nearest_idx, "VehicleCount"] = row["VehicleCount"]

        # Drop the VC-only rows
        df = df[~vc_only].copy()
        df = df.reset_index(drop=True)
        print(f"  VehicleCount: moved {vc_only.sum():,} values to nearest ET rows")

    print(f"  Rows after filtering: {len(df):,}")

    # Compute WorldClock
    df["WorldClock"] = df["ts_sec"].apply(
        lambda s: (base_time + timedelta(seconds=s)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    )
    # Absolute timestamp for GPS/EEG alignment
    # Use pandas Timestamp to match GPS timestamps (both treat naive datetimes as UTC).
    # Python datetime.timestamp() uses local TZ (CET = UTC+1) causing 3600s mismatch.
    base_ts_utc = pd.Timestamp(base_time).value / 1e9  # nanoseconds -> seconds (UTC)
    df["abs_ts"] = base_ts_utc + df["ts_sec"]

    # --- Step 2: GPS interpolation ---
    gps_path = drv["gps_path"]
    if gps_path is None:
        print(f"  WARNING: No GPS file found - Latitude/Longitude will be NaN")
        df["Latitude"] = np.nan
        df["Longitude"] = np.nan
    else:
        print(f"  GPS: {os.path.basename(gps_path)}")
        gps = load_gps(gps_path)
        # Filter GPS to relevant time range
        abs_min = df["abs_ts"].min() - 300  # 5 min buffer
        abs_max = df["abs_ts"].max() + 300
        gps_drive = gps[(gps["timestamp_s"] >= abs_min) & (gps["timestamp_s"] <= abs_max)]
        if len(gps_drive) < 2:
            print(f"  WARNING: Not enough GPS points ({len(gps_drive)}) - coordinates may be inaccurate")
            df["Latitude"] = np.nan
            df["Longitude"] = np.nan
        else:
            gps_ts = gps_drive["timestamp_s"].values
            df["Latitude"] = np.interp(df["abs_ts"].values, gps_ts, gps_drive["lat"].values)
            df["Longitude"] = np.interp(df["abs_ts"].values, gps_ts, gps_drive["lon"].values)
            print(f"  GPS: {len(gps_drive)} reference points, "
                  f"lat [{df['Latitude'].min():.4f}, {df['Latitude'].max():.4f}], "
                  f"lon [{df['Longitude'].min():.4f}, {df['Longitude'].max():.4f}]")

    # --- Step 3: Merge EEG (nearest match, no forward-fill) ---
    eeg_file = drv["eeg_file"]
    eeg_base_time = drv["eeg_base_time"]
    if eeg_file and os.path.exists(eeg_file):
        eeg = pd.read_csv(eeg_file)
        # Convert EEG window (seconds after eeg_base_time) to absolute Unix timestamp
        eeg_base_ts_utc = pd.Timestamp(eeg_base_time).value / 1e9
        eeg["abs_ts"] = eeg_base_ts_utc + eeg["window"]
        eeg = eeg.sort_values("abs_ts").reset_index(drop=True)

        # For each EEG 10s value, place it on the nearest ET row only
        for col in EEG_METRICS:
            df[col] = np.nan

        et_ts = df["abs_ts"].values
        for _, eeg_row in eeg.iterrows():
            nearest_idx = np.argmin(np.abs(et_ts - eeg_row["abs_ts"]))
            for col in EEG_METRICS:
                df.iat[nearest_idx, df.columns.get_loc(col)] = eeg_row[col]

        n_eeg_filled = df[EEG_METRICS[0]].notna().sum()
        print(f"  EEG: {len(eeg)} windows, {n_eeg_filled:,}/{len(df):,} rows filled "
              f"({100*n_eeg_filled/len(df):.1f}%)")
    else:
        if eeg_file:
            print(f"  WARNING: EEG file not found: {eeg_file}")
        else:
            print(f"  EEG: no EEG data for this TP")
        for col in EEG_METRICS:
            df[col] = np.nan

    # --- Step 4: Assemble and write ---
    # Rename columns
    df = df.rename(columns={"Event Label": "EventMarker"})

    # Select and order output columns
    out_cols = [
        "Row", "Timestamp", "WorldClock",
        "Latitude", "Longitude", "EventMarker",
        "ET_EstimatedIntersection_ObjectIndex",
        "ET_PupilDiameter", "ET_EyelidOpening",
        "VehicleCount",
    ] + EEG_METRICS

    out_df = df[out_cols].copy()
    out_path = os.path.join(out_dir, f"{label}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"  Output: {out_path}")
    print(f"  Shape: {out_df.shape[0]:,} rows x {out_df.shape[1]} columns")

print(f"\nDone! Output files in: {out_dir}")
