#This python script is provided by Smart Eye to extract saccades and fixations
# ========================================================================
# SACCADE-FIXATION EVENT TAGGING SCRIPT (SMART EYE VERSION 1)
# ========================================================================
# Purpose: This Python script merges Smart Eye saccade/fixation event data (EME format)
#          with iMotions eye tracking log files containing Area of Interest (AOI) information.
#          It creates enriched datasets by tagging each log entry with corresponding
#          fixation or saccade events and their characteristics.
#
# What it does:
# - Loads Smart Eye EME (Eye Movement Events) data containing fixation/saccade events
# - Processes timestamp alignment and calculates event durations and offsets
# - Matches participants between EME data and AOI log files using movie-path
# - Tags each AOI log entry with corresponding fixation (evt=1) or saccade (evt=2) events
# - Adds event duration, event ID, and saccade amplitude information
# - Creates enriched output files combining spatial (AOI) and temporal (event) data
#
# Data processing workflow:
# 1. Load EME data and filter out rows without fixation/saccade information
# 2. Calculate event durations and timestamp offsets for precise matching
# 3. Determine event type (fixation vs saccade) based on duration data
# 4. For each participant: load corresponding AOI log file
# 5. Match timestamps between events and log entries
# 6. Tag log entries with event information (type, ID, duration, amplitude)
# 7. Save enriched files with "_SaFi.csv" suffix
#
# Key features:
# - Precise timestamp-based event-to-log matching
# - Support for both fixation and saccade events
# - Robust error handling for missing files
# - Automatic participant matching via filename patterns
# - Preserves original AOI data while adding event information
#
# Input files:
# - EME data: Smart Eye event data (data-eme-imotions.csv)
# - Log files: iMotions AOI data (*.csv files in log directory)
#
# Output: Enriched CSV files (*_SaFi.csv) with combined AOI and event data
# ========================================================================


import os
import numpy as np
import pandas as pd

# === Config ===
COL_TIMESTAMP = "ET_RealTimeClock"
COLS_DATA = ["ET_GazeHeading", "ET_GazePitch", "ET_IntersectionObjectIndex"]
EVT_MAP = {"eme-fixation-duration": 1, "eme-saccade-duration": 2}

log_dir = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData"
eme_path = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData/data-eme/data-eme-imotions.csv"
output_dir = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData/output"  # <- change if needed
os.makedirs(output_dir, exist_ok=True)

# === Load and preprocess fixation/saccade data ===
data_eme = pd.read_csv(eme_path)

# Filter out rows with no fixation or saccade duration
data_eme = data_eme.dropna(subset=["eme-fixation-duration", "eme-saccade-duration"], how="all").reset_index(drop=True)

# Calculate duration and offset
data_eme["duration"] = data_eme[["eme-fixation-duration", "eme-saccade-duration"]].max(axis=1)
data_eme["RealTimeClock"] = data_eme["RealTimeClock"].astype(np.uint64)
data_eme["RealTimeClock-offset"] = data_eme["RealTimeClock"] + (data_eme["duration"] * 1e7).astype(np.uint64) - 1

# Determine event type (1 = fixation, 2 = saccade)
data_eme["evt"] = data_eme[["eme-fixation-duration", "eme-saccade-duration"]].idxmax(axis=1).replace(EVT_MAP)

# === Loop through AOI logs ===
for mpath, group in data_eme.groupby("movie-path"):
    mname = os.path.basename(mpath)
    log_path = os.path.join(log_dir, mname)

    # Load participant AOI data
    try:
        log = pd.read_csv(log_path, usecols=[COL_TIMESTAMP, *COLS_DATA], comment="#")
    except Exception as e:
        print(f"❌ Failed to read {log_path}: {e}")
        continue

    if COL_TIMESTAMP not in log.columns:
        print(f"⚠️ Skipping {mname}: missing {COL_TIMESTAMP}")
        continue

    log = log.dropna(subset=[COL_TIMESTAMP]).reset_index(drop=True)
    log[COL_TIMESTAMP] = log[COL_TIMESTAMP].astype(np.uint64)

    # Initialize event columns
    log["evt"] = np.nan
    log["event_id"] = np.nan
    log["duration"] = np.nan
    log["saccade_amplitude"] = np.nan

    # Tag each AOI row with matching event
    for i, event in group.iterrows():
        mask = (log[COL_TIMESTAMP] >= event["RealTimeClock"]) & (log[COL_TIMESTAMP] <= event["RealTimeClock-offset"])
        if mask.any():
            log.loc[mask, "evt"] = event["evt"]
            log.loc[mask, "event_id"] = i
            log.loc[mask, "duration"] = event["duration"]
            log.loc[mask, "saccade_amplitude"] = event.get("eme-saccade-amplitude", np.nan)

    # Save tagged file
    output_path = os.path.join(output_dir, f"{os.path.splitext(mname)[0]}_SaFi.csv")
    log.to_csv(output_path, index=False)
    print(f"✅ Saved tagged file to: {output_path}")

