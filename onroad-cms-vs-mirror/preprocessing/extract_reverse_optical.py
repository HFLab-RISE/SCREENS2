import os
import pandas as pd
from datetime import datetime, timedelta

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# Optical files with their recording start times
optical_files = {
    "drive1": {
        "path": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive1.csv"),
        "rec_start": datetime(2026, 2, 26, 15, 48, 10, 650000),
        "out": os.path.join(base_dir, "Optical_reverse_section_drive1.csv"),
    },
    "drive2": {
        "path": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive2.csv"),
        "rec_start": datetime(2026, 2, 26, 18, 1, 36, 382000),
        "out": os.path.join(base_dir, "Optical_reverse_section_drive2.csv"),
    },
}

for drive, info in optical_files.items():
    print(f"\n{'='*60}")
    print(f"Processing Optical {drive}...")
    print(f"{'='*60}")

    df = pd.read_csv(info["path"], skiprows=29, low_memory=False)
    print(f"Loaded {len(df)} rows")

    # Find event label column
    event_col = None
    for col in df.columns:
        if df[col].astype(str).str.contains("START_REVERSE", na=False).any():
            event_col = col
            break
    print(f"Event label column: '{event_col}'")

    # Find markers
    start_idx = df.index[df[event_col].astype(str).str.contains("START_REVERSE", na=False)][0]
    end_idx = df.index[df[event_col].astype(str).str.contains("END_REVERSE", na=False)][0]

    ts_col = "Timestamp"
    start_ts = float(df.loc[start_idx, ts_col])
    end_ts = float(df.loc[end_idx, ts_col])
    duration = (end_ts - start_ts) / 1000

    rev_start_abs = info["rec_start"] + timedelta(milliseconds=start_ts)
    rev_end_abs = info["rec_start"] + timedelta(milliseconds=end_ts)

    print(f"START_REVERSE at row {start_idx}, timestamp {start_ts:.3f} ms")
    print(f"  Absolute: {rev_start_abs.strftime('%H:%M:%S.%f')[:-3]}")
    print(f"END_REVERSE at row {end_idx}, timestamp {end_ts:.3f} ms")
    print(f"  Absolute: {rev_end_abs.strftime('%H:%M:%S.%f')[:-3]}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Rows: {end_idx - start_idx + 1}")

    # Extract section
    df_section = df.loc[start_idx:end_idx].copy()
    df_section["Absolute_Time"] = df_section[ts_col].apply(
        lambda ms: (info["rec_start"] + timedelta(milliseconds=float(ms))).strftime("%H:%M:%S.%f")[:-3]
        if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit() else ""
    )
    df_section["Elapsed_Seconds"] = df_section[ts_col].apply(
        lambda ms: round((float(ms) - start_ts) / 1000, 3)
        if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit() else ""
    )

    df_section.to_csv(info["out"], index=False)
    print(f"Saved to: {info['out']}")

# Summary of all reverse sections
print(f"\n{'='*60}")
print("SUMMARY OF ALL REVERSE SECTIONS")
print(f"{'='*60}")
print(f"{'Condition':<20} {'Drive':<8} {'Duration (s)':<14} {'Absolute Time Range'}")
print(f"{'-'*70}")
print(f"{'CMS':<20} {'1':<8} {'41.92':<14} 17:10:54 - 17:11:36")
print(f"{'CMS':<20} {'2':<8} {'80.97':<14} 19:14:22 - 19:15:43")
print(f"{'Optical':<20} {'1':<8} {(7366545.859-7339809.918)/1000:<14.2f} {(datetime(2026,2,26,15,48,10,650000)+timedelta(milliseconds=7339809.918)).strftime('%H:%M:%S')} - {(datetime(2026,2,26,15,48,10,650000)+timedelta(milliseconds=7366545.859)).strftime('%H:%M:%S')}")
print(f"{'Optical':<20} {'2':<8} {(6321665.586-6284618.507)/1000:<14.2f} {(datetime(2026,2,26,18,1,36,382000)+timedelta(milliseconds=6284618.507)).strftime('%H:%M:%S')} - {(datetime(2026,2,26,18,1,36,382000)+timedelta(milliseconds=6321665.586)).strftime('%H:%M:%S')}")
