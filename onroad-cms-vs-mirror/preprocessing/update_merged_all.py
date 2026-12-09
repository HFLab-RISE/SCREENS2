"""Update all TP1-10 merged CSVs: AoI names, blank separator rows, subjective scores."""
import pandas as pd
import numpy as np
import os

base = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base, "merged")

# ---- AoI mappings ----
aoi_labels_cms = {
    -1: "No AoI", 1: "Left (class 2)", 2: "Left (class 4)",
    3: "Instrument cluster", 4: "SID", 5: "Buttons",
    6: "Right (class 2)", 7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}
aoi_labels_cms_tp2 = {
    -1: "No AoI", 1: "Left (class 2)", 2: "Instrument cluster",
    3: "SID", 4: "Buttons", 5: "Right (class 2)", 6: "Class 5", 7: "Class 6",
}
aoi_labels_mirror = {
    -1: "No AoI", 1: "Instrument cluster", 2: "SID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}

# ---- Subjective scores (all TPs) ----
all_scores = {
    "TP1": {
        "CMS_drive1": {"KSS": 5, "VFS": 2, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 6, "VFS": 2, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 6, "VFS": 2, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 6, "VFS": 3, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
    },
    "TP2": {
        "CMS_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 3, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 1, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 3, "VFS": 1, "NASA_mental": 1, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
    },
    "TP3": {
        "CMS_drive1": {"KSS": 5, "VFS": 2, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "CMS_drive2": {"KSS": 7, "VFS": 2, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "Mirror_drive1": {"KSS": 6, "VFS": 3, "NASA_mental": 3, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 2, "NASA_frustration": 2},
        "Mirror_drive2": {"KSS": 7, "VFS": 2, "NASA_mental": 3, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 2, "NASA_frustration": 1},
    },
    "TP4": {
        "CMS_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 5, "NASA_physical": 5, "NASA_time_pressure": 1, "NASA_goal_satisfied": 3, "NASA_effort": 2, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 3, "VFS": 1, "NASA_mental": 2, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 2, "NASA_effort": 2, "NASA_frustration": 2},
        "Mirror_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 2, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 3, "NASA_effort": 2, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 2, "NASA_goal_satisfied": 2, "NASA_effort": 2, "NASA_frustration": 3},
    },
    "TP5": {
        "CMS_drive1": {"KSS": 4, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "CMS_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 5, "VFS": 2, "NASA_mental": 3, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 2, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
    },
    "TP6": {
        "CMS_drive1": {"KSS": 2, "VFS": 1, "NASA_mental": 3, "NASA_physical": 1, "NASA_time_pressure": 2, "NASA_goal_satisfied": 5, "NASA_effort": 2, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 3, "VFS": 2, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "Mirror_drive1": {"KSS": 1, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "Mirror_drive2": {"KSS": 1, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
    },
    "TP7": {
        "CMS_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 1, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 3, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 4, "NASA_effort": 2, "NASA_frustration": 1},
    },
    "TP8": {
        "CMS_drive1": {"KSS": 5, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 2, "NASA_frustration": 2},
        "CMS_drive2": {"KSS": 5, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 5, "VFS": 1, "NASA_mental": 1, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 1, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 6, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 1, "NASA_effort": 1, "NASA_frustration": 1},
    },
    "TP9": {
        "CMS_drive1": {"KSS": 4, "VFS": 1, "NASA_mental": 2, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "CMS_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive1": {"KSS": 4, "VFS": 2, "NASA_mental": 5, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
        "Mirror_drive2": {"KSS": 4, "VFS": 2, "NASA_mental": 3, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 2, "NASA_frustration": 1},
    },
    "TP10": {
        "CMS_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 2, "NASA_physical": 2, "NASA_time_pressure": 2, "NASA_goal_satisfied": 5, "NASA_effort": 2, "NASA_frustration": 3},
        "CMS_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 2, "NASA_physical": 2, "NASA_time_pressure": 2, "NASA_goal_satisfied": 5, "NASA_effort": 3, "NASA_frustration": 2},
        "Mirror_drive1": {"KSS": 3, "VFS": 1, "NASA_mental": 1, "NASA_physical": 2, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 2},
        "Mirror_drive2": {"KSS": 4, "VFS": 1, "NASA_mental": 1, "NASA_physical": 1, "NASA_time_pressure": 1, "NASA_goal_satisfied": 5, "NASA_effort": 1, "NASA_frustration": 1},
    },
}

subj_cols = ["KSS", "VFS", "NASA_mental", "NASA_physical", "NASA_time_pressure",
             "NASA_goal_satisfied", "NASA_effort", "NASA_frustration"]
aoi_col = "ET_EstimatedIntersection_ObjectIndex"


def map_aoi(v, lmap):
    if pd.isna(v):
        return np.nan
    try:
        return lmap.get(int(float(v)), f"AoI {int(float(v))}")
    except (ValueError, TypeError):
        return v  # already a string


for tp_num in range(1, 11):
    tp = f"TP{tp_num}"
    for cond in ["CMS", "Mirror"]:
        for drive in ["drive1", "drive2"]:
            fname = os.path.join(merged_dir, f"{tp}_{cond}_{drive}.csv")
            key = f"{cond}_{drive}"

            if not os.path.exists(fname):
                print(f"  SKIP (not found): {fname}")
                continue

            df = pd.read_csv(fname, low_memory=False)

            # 1. Map AoI numbers to names (only if still numeric)
            if aoi_col in df.columns:
                if cond == "CMS" and tp == "TP2":
                    lmap = aoi_labels_cms_tp2
                elif cond == "CMS":
                    lmap = aoi_labels_cms
                else:
                    lmap = aoi_labels_mirror

                sample = df[aoi_col].dropna().head(5)
                if len(sample) > 0 and not isinstance(sample.iloc[0], str):
                    df[aoi_col] = df[aoi_col].apply(lambda v: map_aoi(v, lmap))

            # 2. Add blank separator rows if END_DRIVE and START_REVERSE are consecutive
            has_end = df[df["EventMarker"] == "END_DRIVE"]
            has_rev = df[df["EventMarker"] == "START_REVERSE"]
            if len(has_end) > 0 and len(has_rev) > 0:
                end_idx = has_end.index[0]
                rev_idx = has_rev.index[0]
                if rev_idx == end_idx + 1:
                    blank = pd.DataFrame({c: np.nan for c in df.columns}, index=range(50))
                    df = pd.concat([df.iloc[:rev_idx], blank, df.iloc[rev_idx:]], ignore_index=True)
                    df["Row"] = range(len(df))

            # 3. Add subjective scores
            scores = all_scores[tp][key]
            for col in subj_cols:
                df[col] = scores[col]

            # Clear on blank separator rows
            blank_mask = df["Timestamp"].isna()
            for col in subj_cols:
                df.loc[blank_mask, col] = np.nan

            df.to_csv(fname, index=False)
            s = scores
            print(f"{tp} {cond} {drive}: OK | KSS={s['KSS']}, VFS={s['VFS']}, "
                  f"NASA=[{s['NASA_mental']},{s['NASA_physical']},{s['NASA_time_pressure']},"
                  f"{s['NASA_goal_satisfied']},{s['NASA_effort']},{s['NASA_frustration']}]")

print("\nDone!")
