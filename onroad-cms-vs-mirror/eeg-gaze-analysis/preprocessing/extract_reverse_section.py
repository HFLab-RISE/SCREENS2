import os
import pandas as pd
from datetime import datetime, timedelta

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())
csv_path = os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive1.csv")

# Recording start time from file header (line 10)
recording_start = datetime(2026, 2, 25, 15, 7, 34, 143000)

print("Loading CSV (this may take a moment due to file size)...")
df = pd.read_csv(csv_path, skiprows=29, low_memory=False)
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

# Find the event label column (contains START_REVERSE / END_REVERSE)
# The exploration showed it's around column index 217 with header containing "EventLabel" or similar
event_col = None
for col in df.columns:
    if "event" in col.lower() and "label" in col.lower():
        event_col = col
        break

# If not found by name, search all columns for the marker
if event_col is None:
    for col in df.columns:
        if df[col].astype(str).str.contains("START_REVERSE", na=False).any():
            event_col = col
            break

print(f"Event label column: '{event_col}'")

# Find START_REVERSE and END_REVERSE row indices
start_mask = df[event_col].astype(str).str.contains("START_REVERSE", na=False)
end_mask = df[event_col].astype(str).str.contains("END_REVERSE", na=False)

start_idx = df.index[start_mask][0]
end_idx = df.index[end_mask][0]

print(f"START_REVERSE at row {start_idx}, END_REVERSE at row {end_idx}")
print(f"Extracting {end_idx - start_idx + 1} rows")

# Extract rows between START_REVERSE and END_REVERSE (inclusive)
df_section = df.loc[start_idx:end_idx].copy()

# Find the timestamp column (milliseconds from recording start)
ts_col = None
for col in df_section.columns:
    if col.strip().lower() == "timestamp":
        ts_col = col
        break
if ts_col is None:
    # Fallback: likely the second column (first data column)
    ts_col = df_section.columns[1]

print(f"Timestamp column: '{ts_col}'")

# Add absolute datetime column
df_section["Absolute_Time"] = df_section[ts_col].apply(
    lambda ms: (recording_start + timedelta(milliseconds=float(ms))).strftime("%H:%M:%S.%f")[:-3]
    if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit()
    else ""
)

# Add elapsed seconds from START_REVERSE
start_ts = float(df_section[ts_col].iloc[0])
df_section["Elapsed_Seconds"] = df_section[ts_col].apply(
    lambda ms: round((float(ms) - start_ts) / 1000, 3)
    if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit()
    else ""
)

# Save to new CSV
out_path = os.path.join(base_dir, "CMS_reverse_section.csv")
df_section.to_csv(out_path, index=False)

# Print summary
start_time_abs = recording_start + timedelta(milliseconds=float(df_section[ts_col].iloc[0]))
end_time_abs = recording_start + timedelta(milliseconds=float(df_section[ts_col].iloc[-1]))
duration_s = (float(df_section[ts_col].iloc[-1]) - float(df_section[ts_col].iloc[0])) / 1000

print(f"\nSaved to: {out_path}")
print(f"Rows: {len(df_section)}")
print(f"Start timestamp (ms): {df_section[ts_col].iloc[0]}")
print(f"End timestamp (ms):   {df_section[ts_col].iloc[-1]}")
print(f"Absolute start: {start_time_abs.strftime('%H:%M:%S.%f')[:-3]}")
print(f"Absolute end:   {end_time_abs.strftime('%H:%M:%S.%f')[:-3]}")
print(f"Duration: {duration_s:.2f} seconds")
