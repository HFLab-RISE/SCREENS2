import os
import pandas as pd
from datetime import datetime, timedelta

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())
csv_path = os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive2.csv")

# Recording start time for drive2 (from file header)
recording_start = datetime(2026, 2, 25, 17, 21, 38, 393000)

print("Loading CSV (this may take a moment due to file size)...")
df = pd.read_csv(csv_path, skiprows=29, low_memory=False)
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

# Find event label column
event_col = None
for col in df.columns:
    if df[col].astype(str).str.contains("START_REVERSE", na=False).any():
        event_col = col
        break
print(f"Event label column: '{event_col}'")

# Find markers
start_mask = df[event_col].astype(str).str.contains("START_REVERSE", na=False)
end_mask = df[event_col].astype(str).str.contains("END_REVERSE", na=False)
start_idx = df.index[start_mask][0]
end_idx = df.index[end_mask][0]

# Get timestamp column
ts_col = "Timestamp"
start_ts = float(df.loc[start_idx, ts_col])
end_ts = float(df.loc[end_idx, ts_col])

# Calculate absolute times
rev_start_abs = recording_start + timedelta(milliseconds=start_ts)
rev_end_abs = recording_start + timedelta(milliseconds=end_ts)
duration = (end_ts - start_ts) / 1000

print(f"\nSTART_REVERSE at row {start_idx}")
print(f"  Timestamp: {start_ts:.3f} ms")
print(f"  Absolute:  {rev_start_abs.strftime('%H:%M:%S.%f')[:-3]}")
print(f"END_REVERSE at row {end_idx}")
print(f"  Timestamp: {end_ts:.3f} ms")
print(f"  Absolute:  {rev_end_abs.strftime('%H:%M:%S.%f')[:-3]}")
print(f"Duration: {duration:.2f} seconds")
print(f"Rows: {end_idx - start_idx + 1}")

# Check against 2nd 2hr workload file
# Window 310 = 17:24:45, each window step of 10 = 10 seconds
wl_ref_time = datetime(2026, 2, 25, 17, 24, 45)
wl_ref_window = 310

w_start = wl_ref_window + (rev_start_abs - wl_ref_time).total_seconds()
w_end = wl_ref_window + (rev_end_abs - wl_ref_time).total_seconds()

print(f"\n--- Workload file match (2nd 2hr, window 310=17:24:45) ---")
print(f"Reverse START -> window {w_start:.1f} (rounded: {int(w_start // 10 * 10)})")
print(f"Reverse END   -> window {w_end:.1f} (rounded: {int(w_end // 10 * 10)})")
print(f"2nd 2hr workload range: window 310 to 6870")

if w_start >= 310 and w_end <= 6870:
    print(">>> MATCH! Reversing falls WITHIN the 2nd 2hr workload file <<<")
elif w_start >= 310:
    print(f">>> Reversing STARTS inside but may extend beyond (max 6870) <<<")
else:
    print(f">>> Reversing is OUTSIDE the 2nd 2hr workload file <<<")

# Extract section
print("\nExtracting reverse section...")
df_section = df.loc[start_idx:end_idx].copy()

df_section["Absolute_Time"] = df_section[ts_col].apply(
    lambda ms: (recording_start + timedelta(milliseconds=float(ms))).strftime("%H:%M:%S.%f")[:-3]
    if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit() else ""
)
df_section["Elapsed_Seconds"] = df_section[ts_col].apply(
    lambda ms: round((float(ms) - start_ts) / 1000, 3)
    if pd.notna(ms) and str(ms).replace(".", "").replace("-", "").isdigit() else ""
)

out_path = os.path.join(base_dir, "CMS_reverse_section_drive2.csv")
df_section.to_csv(out_path, index=False)
print(f"Saved to: {out_path}")
print(f"Rows: {len(df_section)}")
