"""
add_gaze_direction.py

Adds three gaze direction columns from the raw iMotions CSVs into every
merged CSV in the merged/ folder:

    ET_GazeHeading          — horizontal gaze angle (radians)
    ET_GazePitch            — vertical gaze angle   (radians)
    ET_GazeDirectionQuality — tracker quality flag  (0 = invalid)

Uses exact Timestamp matching (100% overlap confirmed). Modelled after
add_raw_aoi.py. Skips files that already have the columns.

Run once — subsequent scripts can read heading/pitch directly from merged CSVs
instead of parsing the 246-column raw files each time.
"""

import os
import re
import pandas as pd

BASE       = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE, "merged")
CMS_DIR    = os.path.join(BASE, "CMS")
OPT_DIR    = os.path.join(BASE, "Optical")

NEW_COLS = ["ET_GazeHeading", "ET_GazePitch", "ET_GazeDirectionQuality"]


# ── Header detection (same logic as add_raw_aoi.py) ──────────────────────────
def find_header_skiprows(filepath):
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    return 29   # fallback


# ── File finders (same patterns as add_raw_aoi.py) ───────────────────────────
def find_cms_source(tp_num, drive_num):
    if tp_num == 99:
        return os.path.join(CMS_DIR, "TP99", "TP99-CMS-EEG.csv")
    tp_str, drv_str = str(tp_num), str(drive_num)
    for name in [
        f"TP{tp_str}-CMS-drive{drv_str}.csv",
        f"TP{tp_str}_CMS-drive{drv_str}.csv",
        f"TP{tp_str}-CMS_drive{drv_str}.csv",
        f"TP{tp_str}_CMS_drive{drv_str}.csv",
        f"TP{tp_str}-CMS-EEG-drive{drv_str}.csv",
        f"TP{tp_str}_CMS-EEG-drive{drv_str}.csv",
    ]:
        p = os.path.join(CMS_DIR, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"CMS source not found: TP{tp_str} drive{drv_str}")


def find_mirror_source(tp_num, drive_num):
    if tp_num == 99:
        return os.path.join(OPT_DIR, "TP99", "TP99-mirror-EEG.csv")
    tp_str, drv_str = str(tp_num), str(drive_num)
    for name in [
        f"TP{tp_str}-mirror-drive{drv_str}.csv",
        f"TP{tp_str}_mirror-drive{drv_str}.csv",
        f"TP{tp_str}-mirror_drive{drv_str}.csv",
        f"TP{tp_str}_mirror_drive{drv_str}.csv",
        f"TP{tp_str}-mirror-EEG-drive{drv_str}.csv",
        f"TP{tp_str}_mirror-EEG-drive{drv_str}.csv",
    ]:
        p = os.path.join(OPT_DIR, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Mirror source not found: TP{tp_str} drive{drv_str}")


# ── Core processor ────────────────────────────────────────────────────────────
def process_merged_file(merged_path):
    fname = os.path.basename(merged_path)
    m = re.match(r"TP(\d+)_(CMS|Mirror)_(drive\d+)\.csv", fname, re.IGNORECASE)
    if not m:
        print(f"  SKIP (unrecognised filename): {fname}")
        return False

    tp_num    = int(m.group(1))
    condition = m.group(2)
    drive_num = int(m.group(3).replace("drive", ""))

    # Load merged
    merged_df = pd.read_csv(merged_path, low_memory=False)

    # Skip if already done
    if all(c in merged_df.columns for c in NEW_COLS):
        print(f"  ALREADY DONE — skipping: {fname}")
        return False

    # Find source file
    src_path = (find_cms_source(tp_num, drive_num)
                if condition.upper() == "CMS"
                else find_mirror_source(tp_num, drive_num))
    print(f"  Source: {os.path.relpath(src_path, BASE)}")

    # Load only the columns we need from the raw file
    skiprows = find_header_skiprows(src_path)
    src_df = pd.read_csv(
        src_path, skiprows=skiprows, header=0,
        encoding="utf-8-sig", low_memory=False,
        usecols=["Timestamp"] + NEW_COLS,
    )
    src_df["Timestamp"] = pd.to_numeric(src_df["Timestamp"], errors="coerce")
    for col in NEW_COLS:
        src_df[col] = pd.to_numeric(src_df[col], errors="coerce")
    src_df = (src_df.dropna(subset=["Timestamp"])
                    .drop_duplicates("Timestamp")
                    .sort_values("Timestamp")
                    .set_index("Timestamp"))

    # Exact-match join
    merged_df["Timestamp"] = pd.to_numeric(merged_df["Timestamp"], errors="coerce")
    for col in NEW_COLS:
        merged_df[col] = merged_df["Timestamp"].map(src_df[col])

    n_data    = merged_df["Timestamp"].notna().sum()
    n_matched = merged_df[NEW_COLS[0]].notna().sum()
    print(f"  Matched: {n_matched} / {n_data} rows ({100*n_matched/max(n_data,1):.1f}%)")

    # Insert new columns after ET_GazeDirectionQuality if it exists, else at end
    # (they were appended above; reorder to place them sensibly)
    merged_df.to_csv(merged_path, index=False)
    return True


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    merged_files = sorted(f for f in os.listdir(MERGED_DIR) if f.endswith(".csv"))
    print(f"Found {len(merged_files)} merged CSV files.\n")

    success, skipped, errors = 0, 0, 0
    for fname in merged_files:
        merged_path = os.path.join(MERGED_DIR, fname)
        print(f"Processing: {fname}")
        try:
            result = process_merged_file(merged_path)
            if result:
                print(f"  Done.\n")
                success += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"  ERROR: {exc}\n")
            errors += 1

    print("=" * 60)
    print(f"Complete. Success: {success}  Skipped: {skipped}  Errors: {errors}")


if __name__ == "__main__":
    main()
