#This python script is provided by Smart Eye to extract saccades and fixations
# ========================================================================
# SACCADE-FIXATION EVENT TAGGING SCRIPT (SMART EYE VERSION 2)
# ========================================================================
# Purpose: This enhanced Python script merges Smart Eye saccade/fixation event data (EME format)
#          with preprocessed iMotions eye tracking files containing Area of Interest (AOI) data.
#          This version works with column-extracted and filtered data files for improved
#          processing efficiency and includes additional data columns.
#
# What it does:
# - Loads Smart Eye EME (Eye Movement Events) data containing fixation/saccade events
# - Processes preprocessed AOI files (*_CX_filtered.csv) instead of raw data
# - Includes additional data columns (eyelid opening, vehicle count, standstill status)
# - Tags each AOI log entry with corresponding fixation (evt=1) or saccade (evt=2) events
# - Adds event duration, event ID, and saccade amplitude information
# - Creates comprehensive enriched output files for advanced analysis
#
# Improvements over version 1:
# - Works with preprocessed column-extracted files (*_CX_filtered.csv)
# - Includes additional sensor data columns for richer analysis
# - More robust file path handling and naming conventions
# - Enhanced error handling and validation
# - Optimized for preprocessed data pipeline workflow
#
# Data processing workflow:
# 1. Load EME data and filter out rows without fixation/saccade information
# 2. Calculate event durations and timestamp offsets for precise matching
# 3. Determine event type (fixation vs saccade) based on duration data
# 4. For each participant: load corresponding preprocessed AOI file
# 5. Match timestamps between events and log entries with high precision
# 6. Tag log entries with event information (type, ID, duration, amplitude)
# 7. Save enriched files with "_CX_filtered_SaFi.csv" suffix
#
# Data columns included:
# - Core: Timestamp, gaze heading/pitch, AOI information
# - Additional: Eyelid opening, vehicle count, standstill status
# - Event tags: Event type, ID, duration, saccade amplitude
#
# Input files:
# - EME data: Smart Eye event data (data-eme-imotions.csv)
# - Preprocessed files: Column-extracted and filtered AOI data (*_CX_filtered.csv)
#
# Output: Enriched CSV files (*_CX_filtered_SaFi.csv) ready for comprehensive analysis
# ========================================================================

import os
import numpy as np
import pandas as pd

# === Config ===
COL_TIMESTAMP = "ET_RealTimeClock"
COLS_DATA = ["ET_GazeHeading", "ET_GazePitch", "ET_EstimatedIntersection_ObjectIndex"]
ADDITIONAL_COLS = ["ET_EyelidOpening", "VehicleCount", "Stand_still active"]
EVT_MAP = {"eme-fixation-duration": 1, "eme-saccade-duration": 2}

# Paths
log_dir = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData/Processed data/Column extract filtered"
eme_path = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData/data-eme/data-eme-imotions.csv"
output_dir = "C:/path/to/Documents/iMotions/Export/Screens2 study/SensorData/output"
os.makedirs(output_dir, exist_ok=True)

# === Load and preprocess fixation/saccade data ===
data_eme = pd.read_csv(eme_path)
data_eme = data_eme.dropna(subset=["eme-fixation-duration", "eme-saccade-duration"], how="all").reset_index(drop=True)
data_eme["duration"] = data_eme[["eme-fixation-duration", "eme-saccade-duration"]].max(axis=1)
data_eme["RealTimeClock"] = data_eme["RealTimeClock"].astype(np.uint64)
data_eme["RealTimeClock-offset"] = data_eme["RealTimeClock"] + (data_eme["duration"] * 1e7).astype(np.uint64) - 1
data_eme["evt"] = data_eme[["eme-fixation-duration", "eme-saccade-duration"]].idxmax(axis=1).replace(EVT_MAP)

# === Loop through each participant ===
for mpath, group in data_eme.groupby("movie-path"):
    base = os.path.splitext(os.path.basename(mpath))[0]
    cx_file = f"{base}_CX_filtered.csv"
    log_path = os.path.join(log_dir, cx_file)

    if not os.path.exists(log_path):
        print(f"❌ File not found: {log_path}")
        continue

    try:
        log = pd.read_csv(log_path, usecols=[COL_TIMESTAMP, *COLS_DATA, *ADDITIONAL_COLS], comment="#")
    except Exception as e:
        print(f"❌ Failed to read {log_path}: {e}")
        continue

    if COL_TIMESTAMP not in log.columns:
        print(f"⚠️ Skipping {cx_file}: missing {COL_TIMESTAMP}")
        continue

    log = log.dropna(subset=[COL_TIMESTAMP]).reset_index(drop=True)
    log[COL_TIMESTAMP] = log[COL_TIMESTAMP].astype(np.uint64)

    # Initialize tagging columns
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

    # Save output
    output_file = f"{base}_CX_filtered_SaFi.csv"
    output_path = os.path.join(output_dir, output_file)
    log.to_csv(output_path, index=False)
    print(f"✅ Saved tagged file to: {output_path}")

