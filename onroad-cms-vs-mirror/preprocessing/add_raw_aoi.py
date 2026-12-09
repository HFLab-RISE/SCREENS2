"""
add_raw_aoi.py

Adds the raw ET_IntersectionObjectIndex column (mapped to AoI names) to all
merged CSV files in the merged/ folder. The raw integer is read from the
original source CSVs and mapped using the same AoI label dictionaries.
"""

import os
import re
import pandas as pd

BASE = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE, "merged")
CMS_DIR = os.path.join(BASE, "CMS")
OPTICAL_DIR = os.path.join(BASE, "Optical")

# ── AoI label mappings ──────────────────────────────────────────────────────
aoi_labels_cms = {
    -1: "No AoI", 1: "Left (class 2)", 2: "Left (class 4)", 3: "Instrument cluster",
    4: "SID", 5: "Buttons", 6: "Right (class 2)", 7: "Right (class 4)",
    8: "Class 5", 9: "Class 6",
}
aoi_labels_cms_tp2 = {
    -1: "No AoI", 1: "Left (class 2)", 2: "Instrument cluster", 3: "SID",
    4: "Buttons", 5: "Right (class 2)", 6: "Class 5", 7: "Class 6",
}
aoi_labels_mirror = {
    -1: "No AoI", 1: "Instrument cluster", 2: "SID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}


def find_header_skiprows(filepath):
    """
    Return the number of rows to skip so that pd.read_csv lands on the
    actual column-header row (the one that starts with 'Row,').
    TP99 files always have the header at line index 29 (0-based).
    Others: scan for the 'Row,' marker.
    """
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    # Fallback: TP99 fixed position
    return 29


def load_source_csv(filepath):
    """
    Load a source iMotions CSV and return a DataFrame with at least
    ['Timestamp', 'ET_IntersectionObjectIndex'].
    """
    skiprows = find_header_skiprows(filepath)
    df = pd.read_csv(
        filepath,
        skiprows=skiprows,
        encoding="utf-8-sig",
        low_memory=False,
    )
    # Drop the metadata rows that start with '#' (sometimes they leak through
    # when skiprows detection is off — guard against it)
    if "Timestamp" not in df.columns:
        raise ValueError(f"'Timestamp' column not found in {filepath}")
    if "ET_IntersectionObjectIndex" not in df.columns:
        raise ValueError(f"'ET_IntersectionObjectIndex' not found in {filepath}")

    df = df[["Timestamp", "ET_IntersectionObjectIndex"]].copy()
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    df["ET_IntersectionObjectIndex"] = pd.to_numeric(
        df["ET_IntersectionObjectIndex"], errors="coerce"
    )
    df = df.dropna(subset=["Timestamp"])
    df = df.drop_duplicates(subset=["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    return df


def find_cms_source(tp_num, drive_num):
    """
    Locate the CMS source CSV for a given TP number and drive number.
    Handles the many naming variations observed in the data.
    """
    if tp_num == 99:
        return os.path.join(CMS_DIR, "TP99", "TP99-CMS-EEG.csv")

    tp_str = str(tp_num)
    drive_str = str(drive_num)

    # Possible filename patterns (all found in the CMS/ folder)
    candidates = [
        f"TP{tp_str}-CMS-drive{drive_str}.csv",
        f"TP{tp_str}_CMS-drive{drive_str}.csv",
        f"TP{tp_str}-CMS_drive{drive_str}.csv",
        f"TP{tp_str}_CMS_drive{drive_str}.csv",
        f"TP{tp_str}-CMS-EEG-drive{drive_str}.csv",
        f"TP{tp_str}_CMS-EEG-drive{drive_str}.csv",
    ]
    for name in candidates:
        path = os.path.join(CMS_DIR, name)
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"Cannot find CMS source for TP{tp_str} drive{drive_str} in {CMS_DIR}"
    )


def find_mirror_source(tp_num, drive_num):
    """
    Locate the Mirror/Optical source CSV for a given TP number and drive number.
    """
    if tp_num == 99:
        return os.path.join(OPTICAL_DIR, "TP99", "TP99-mirror-EEG.csv")

    tp_str = str(tp_num)
    drive_str = str(drive_num)

    candidates = [
        f"TP{tp_str}-mirror-drive{drive_str}.csv",
        f"TP{tp_str}_mirror-drive{drive_str}.csv",
        f"TP{tp_str}-mirror_drive{drive_str}.csv",
        f"TP{tp_str}_mirror_drive{drive_str}.csv",
        f"TP{tp_str}-mirror-EEG-drive{drive_str}.csv",
        f"TP{tp_str}_mirror-EEG-drive{drive_str}.csv",
    ]
    for name in candidates:
        path = os.path.join(OPTICAL_DIR, name)
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"Cannot find Mirror source for TP{tp_str} drive{drive_str} in {OPTICAL_DIR}"
    )


def get_aoi_mapping(tp_num, condition):
    """Return the correct AoI label dict for this participant + condition."""
    if condition.upper() == "CMS":
        if tp_num == 2:
            return aoi_labels_cms_tp2
        return aoi_labels_cms
    else:
        return aoi_labels_mirror


def apply_aoi_mapping(series, mapping):
    """
    Map a numeric series to AoI label strings.
    Values not in the mapping are left as the original integer (as string).
    """
    def _map(val):
        if pd.isna(val):
            return None
        ival = int(val)
        return mapping.get(ival, str(ival))
    return series.apply(_map)


def process_merged_file(merged_path):
    """
    Add ET_IntersectionObjectIndex (mapped) column to one merged CSV file.
    Returns True on success, False if already has the column, raises on error.
    """
    fname = os.path.basename(merged_path)

    # Parse filename: TP{n}_{CMS|Mirror}_{drive1|drive2}.csv
    m = re.match(r"TP(\d+)_(CMS|Mirror)_(drive\d+)\.csv", fname, re.IGNORECASE)
    if not m:
        print(f"  SKIP (unrecognised filename pattern): {fname}")
        return False

    tp_num = int(m.group(1))
    condition = m.group(2)          # 'CMS' or 'Mirror'
    drive_str = m.group(3)          # 'drive1' or 'drive2'
    drive_num = int(drive_str.replace("drive", ""))

    # Read merged file
    merged_df = pd.read_csv(merged_path, low_memory=False)

    # Check if column already exists
    if "ET_IntersectionObjectIndex" in merged_df.columns:
        print(f"  ALREADY HAS column — skipping: {fname}")
        return False

    if "ET_EstimatedIntersection_ObjectIndex" not in merged_df.columns:
        print(f"  WARNING: ET_EstimatedIntersection_ObjectIndex missing in {fname}")

    # Locate source CSV
    if condition.upper() == "CMS":
        src_path = find_cms_source(tp_num, drive_num)
    else:
        src_path = find_mirror_source(tp_num, drive_num)

    print(f"  Source: {os.path.relpath(src_path, BASE)}")

    # Load source
    src_df = load_source_csv(src_path)

    # Get the AoI mapping for this participant + condition
    aoi_map = get_aoi_mapping(tp_num, condition)

    # Map raw integers to labels
    src_df["ET_IntersectionObjectIndex_label"] = apply_aoi_mapping(
        src_df["ET_IntersectionObjectIndex"], aoi_map
    )

    # Build a Timestamp → label lookup (exact match)
    ts_to_label = dict(
        zip(
            src_df["Timestamp"],
            src_df["ET_IntersectionObjectIndex_label"],
        )
    )

    # The merged file's Timestamp column
    merged_df["Timestamp"] = pd.to_numeric(merged_df["Timestamp"], errors="coerce")

    # For rows that are blank separators (NaN Timestamp), we map to None
    new_col = merged_df["Timestamp"].map(ts_to_label)

    # How many merged rows got a match?
    n_merged_data = merged_df["Timestamp"].notna().sum()
    n_matched = new_col.notna().sum()
    print(
        f"  Timestamps matched: {n_matched} / {n_merged_data} data rows "
        f"({100*n_matched/max(n_merged_data,1):.1f}%)"
    )

    # Insert new column right after ET_EstimatedIntersection_ObjectIndex
    if "ET_EstimatedIntersection_ObjectIndex" in merged_df.columns:
        insert_pos = (
            merged_df.columns.get_loc("ET_EstimatedIntersection_ObjectIndex") + 1
        )
    else:
        insert_pos = len(merged_df.columns)

    merged_df.insert(insert_pos, "ET_IntersectionObjectIndex", new_col)

    # Save back (overwrite)
    merged_df.to_csv(merged_path, index=False)
    return True


def main():
    merged_files = sorted(
        f for f in os.listdir(MERGED_DIR) if f.endswith(".csv")
    )
    print(f"Found {len(merged_files)} merged CSV files.\n")

    success = 0
    skipped = 0
    errors = 0

    for fname in merged_files:
        merged_path = os.path.join(MERGED_DIR, fname)
        print(f"Processing: {fname}")
        try:
            result = process_merged_file(merged_path)
            if result:
                print(f"  -> Done.\n")
                success += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"  ERROR: {exc}\n")
            errors += 1

    print("=" * 60)
    print(f"Complete. Success: {success}, Skipped: {skipped}, Errors: {errors}")


if __name__ == "__main__":
    main()
