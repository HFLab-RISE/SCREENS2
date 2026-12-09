"""
detect_aoi_glances.py
=====================
Detects glances into a custom windscreen AOI using Smart Eye Pro head-frame
gaze direction (ET_GazeDirectionX/Y/Z) from the simplified iMotions CSVs.

Coordinate system (Smart Eye Pro head frame)
--------------------------------------------
  +X = right,  +Y = up,  -Z = forward (toward screen / road)
  A unit vector of (0, 0, -1) means looking straight ahead.

AOI definition
--------------
The AOI is a rectangular window in (X, Y) space on that unit sphere, plus a
forward-gaze guard on Z.  Two named presets are provided:

  "full_screen"      -- covers the whole front windscreen
  "bottom_screen"    -- covers the lower portion of the windscreen

Both are calibrated from the ObjectIndex==1 (front-screen hit) distribution
in the data.  All thresholds can be overridden via keyword arguments.

Glance detection
----------------
1. Per-row AOI flag: in_aoi = (X and Y and Z thresholds met)
                              AND (ET_GazeDirectionQuality > 0)
2. Gap merging: consecutive in-AOI runs separated by <= gap_merge_ms are
   stitched into one glance (handles short tracking drop-outs).
3. Duration filter: merged runs shorter than min_dur_ms are discarded
   (removes noise / micro-saccade artefacts).

Output
------
Per session: <session>_glances_<aoi_name>.csv
  Columns: Glance_ID, Start_Row, End_Row, Start_ms, End_ms, Duration_ms,
           N_Samples, Mean_GazeDir_X, Mean_GazeDir_Y,
           Mean_Eye_Heading_rad, Mean_Eye_Pitch_rad,
           Driving_Phase_Mode, ObjectIndex_Mode, Has_Distraction_Task

Diagnostic plot: <session>_aoi_calibration_<aoi_name>.png
  Histograms of GazeDirectionY / X (all rows vs ObjectIndex==1 rows),
  2-D scatter with AOI rectangle, and GazeDirectionY time-series.

Usage
-----
    python detect_aoi_glances.py
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

# ---------------------------------------------------------------------------
# AOI presets  (all thresholds on the unit gaze-direction sphere)
# ---------------------------------------------------------------------------
# Values calibrated from TP3 conceptB ObjectIndex==1 distribution:
#   Y 1st–99th pct: −0.23 to +0.05   X 1st–99th pct: −0.23 to +0.44

AOI_PRESETS = {
    "full_screen": dict(
        name    = "full_screen",
        x_min   = -0.28,   # left edge
        x_max   =  0.48,   # right edge
        y_min   = -0.28,   # bottom edge
        y_max   =  0.07,   # top edge
        z_max   = -0.78,   # forward-gaze guard (Z must be <= this)
    ),
    "bottom_screen": dict(
        name    = "bottom_screen",
        x_min   = -0.28,
        x_max   =  0.48,
        y_min   = -0.28,   # allow slightly below screen
        y_max   = -0.08,   # upper cut-off: below here = lower windscreen
        z_max   = -0.78,
    ),
}

# Glance detection defaults
MIN_DUR_MS    = 100   # minimum glance duration
GAP_MERGE_MS  = 75    # merge gaps shorter than this


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gaze_data(csv_path):
    """
    Load simplified CSV into a list of dicts.
    Numeric columns are pre-converted; missing values become np.nan.
    """
    float_cols = {
        "Timestamp_ms", "ET_GazeDirectionX", "ET_GazeDirectionY",
        "ET_GazeDirectionZ", "ET_GazeDirectionQuality",
        "ET_GazeHeading", "ET_GazePitch",
        "ET_HeadHeading", "ET_HeadPitch",
    }
    int_cols = {"Row"}
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if k in float_cols:
                    try:
                        out[k] = float(v)
                    except (ValueError, TypeError):
                        out[k] = np.nan
                elif k in int_cols:
                    try:
                        out[k] = int(v)
                    except (ValueError, TypeError):
                        out[k] = np.nan
                else:
                    out[k] = v
            rows.append(out)
    return rows


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(rows, print_output=True):
    """
    Compute GazeDirectionY/X percentiles for ObjectIndex==1 (front-screen) rows.
    Returns dict with arrays and stats.
    """
    all_y, all_x = [], []
    screen_y, screen_x = [], []

    for r in rows:
        x = r["ET_GazeDirectionX"]
        y = r["ET_GazeDirectionY"]
        if np.isnan(x) or np.isnan(y):
            continue
        all_y.append(y)
        all_x.append(x)
        if r["ET_IntersectionObjectIndex"] == "1":
            screen_y.append(y)
            screen_x.append(x)

    if print_output:
        pcts = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        print(f"  ObjectIndex==1 rows: {len(screen_y):,} of {len(all_y):,} total")
        print()
        print("  GazeDirectionY percentiles (ObjectIndex==1):")
        for p in pcts:
            print(f"    {p:3d}th: {np.percentile(screen_y, p):+.4f}")
        print()
        print("  GazeDirectionX percentiles (ObjectIndex==1):")
        for p in pcts:
            print(f"    {p:3d}th: {np.percentile(screen_x, p):+.4f}")

    return dict(
        all_y=np.array(all_y), all_x=np.array(all_x),
        screen_y=np.array(screen_y), screen_x=np.array(screen_x),
    )


# ---------------------------------------------------------------------------
# AOI classification
# ---------------------------------------------------------------------------

def classify_aoi(rows, aoi):
    """
    Add 'in_aoi' key to each row.  True when all AOI thresholds are met
    and gaze direction quality is > 0.
    """
    x_min, x_max = aoi["x_min"], aoi["x_max"]
    y_min, y_max = aoi["y_min"], aoi["y_max"]
    z_max        = aoi["z_max"]

    for r in rows:
        x = r["ET_GazeDirectionX"]
        y = r["ET_GazeDirectionY"]
        z = r["ET_GazeDirectionZ"]
        q = r["ET_GazeDirectionQuality"]

        if any(np.isnan(v) for v in (x, y, z)):
            r["in_aoi"] = False
            continue

        r["in_aoi"] = (
            x_min <= x <= x_max
            and y_min <= y <= y_max
            and z <= z_max
            and (not np.isnan(q)) and q > 0
        )
    return rows


# ---------------------------------------------------------------------------
# Glance detection
# ---------------------------------------------------------------------------

def _find_runs(in_aoi_flags):
    """Return list of (start_idx, end_idx) for consecutive True runs."""
    runs, in_run = [], False
    for i, v in enumerate(in_aoi_flags):
        if v and not in_run:
            start = i; in_run = True
        elif not v and in_run:
            runs.append((start, i - 1)); in_run = False
    if in_run:
        runs.append((start, len(in_aoi_flags) - 1))
    return runs


def detect_glances(rows, min_dur_ms=MIN_DUR_MS, gap_merge_ms=GAP_MERGE_MS):
    """
    Detect glances from per-row 'in_aoi' flags.
    Returns a list of dicts, one per valid glance.
    """
    flags = [r["in_aoi"] for r in rows]
    ts    = [r["Timestamp_ms"] for r in rows]

    # Step 1: raw runs
    runs = _find_runs(flags)
    if not runs:
        return []

    # Step 2: merge short gaps
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        gap = ts[s] - ts[merged[-1][1]]
        if gap <= gap_merge_ms:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    # Step 3: filter by minimum duration
    glances = []
    for gid, (s, e) in enumerate(merged, start=1):
        dur = ts[e] - ts[s]
        if dur < min_dur_ms:
            continue

        seg = rows[s:e + 1]
        n   = e - s + 1

        # Mean gaze direction
        gx = np.nanmean([r["ET_GazeDirectionX"] for r in seg])
        gy = np.nanmean([r["ET_GazeDirectionY"] for r in seg])

        # Mean relative eye angles
        eh = np.nanmean([r["ET_GazeHeading"] - r["ET_HeadHeading"]
                         for r in seg
                         if not (np.isnan(r["ET_GazeHeading"])
                                 or np.isnan(r["ET_HeadHeading"]))])
        ep = np.nanmean([r["ET_GazePitch"] - r["ET_HeadPitch"]
                         for r in seg
                         if not (np.isnan(r["ET_GazePitch"])
                                 or np.isnan(r["ET_HeadPitch"]))])

        # Driving phase mode
        phases = [r["Driving_Phase"] for r in seg if r["Driving_Phase"]]
        phase_mode = Counter(phases).most_common(1)[0][0] if phases else ""

        # Object index mode (validation)
        obj_idx = [r["ET_IntersectionObjectIndex"] for r in seg
                   if r["ET_IntersectionObjectIndex"]]
        obj_mode = Counter(obj_idx).most_common(1)[0][0] if obj_idx else ""

        # Distraction task overlap
        has_dt = any(r["Event_Marker"] == "Distraction task" for r in seg)

        glances.append(dict(
            Glance_ID             = gid,
            Start_Row             = rows[s]["Row"],
            End_Row               = rows[e]["Row"],
            Start_ms              = round(ts[s], 3),
            End_ms                = round(ts[e], 3),
            Duration_ms           = round(dur, 1),
            N_Samples             = n,
            Mean_GazeDir_X        = round(gx, 5),
            Mean_GazeDir_Y        = round(gy, 5),
            Mean_Eye_Heading_rad  = round(float(eh), 5) if not np.isnan(eh) else "",
            Mean_Eye_Pitch_rad    = round(float(ep), 5) if not np.isnan(ep) else "",
            Driving_Phase_Mode    = phase_mode,
            ObjectIndex_Mode      = obj_mode,
            Has_Distraction_Task  = has_dt,
        ))

    return glances


# ---------------------------------------------------------------------------
# Diagnostic plot
# ---------------------------------------------------------------------------

def plot_calibration(rows, aoi, glances, out_path):
    """
    Four-panel calibration figure:
      TL: GazeDirectionY histogram (all vs screen)
      TR: GazeDirectionX histogram
      BL: 2D scatter with AOI rectangle
      BR: GazeDirectionY time-series with AOI band and glance onsets
    """
    all_y, all_x, screen_y, screen_x = [], [], [], []
    ts_all, gdir_y_all, in_aoi_all = [], [], []

    for r in rows:
        x = r["ET_GazeDirectionX"]
        y = r["ET_GazeDirectionY"]
        if np.isnan(x) or np.isnan(y):
            continue
        all_y.append(y); all_x.append(x)
        ts_all.append(r["Timestamp_ms"])
        gdir_y_all.append(y)
        in_aoi_all.append(r["in_aoi"])
        if r["ET_IntersectionObjectIndex"] == "1":
            screen_y.append(y); screen_x.append(x)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f'AOI calibration — {aoi["name"]}', fontsize=13)

    kw_all    = dict(bins=80, alpha=0.4, color="#aaaaaa", density=True)
    kw_screen = dict(bins=80, alpha=0.7, color="#1f77b4", density=True)

    # TL: Y histogram
    ax = axes[0, 0]
    ax.hist(all_y,    label="All ET rows",     **kw_all)
    ax.hist(screen_y, label="ObjectIndex==1",  **kw_screen)
    ax.axvspan(aoi["y_min"], aoi["y_max"], color="orange", alpha=0.25, label="AOI y range")
    ax.axvline(aoi["y_min"], color="orange", lw=1.2, ls="--")
    ax.axvline(aoi["y_max"], color="orange", lw=1.2, ls="--")
    ax.set_xlabel("GazeDirectionY"); ax.set_ylabel("Density")
    ax.set_title("Vertical gaze distribution")
    ax.legend(fontsize=7)

    # TR: X histogram
    ax = axes[0, 1]
    ax.hist(all_x,    label="All ET rows",    **kw_all)
    ax.hist(screen_x, label="ObjectIndex==1", **kw_screen)
    ax.axvspan(aoi["x_min"], aoi["x_max"], color="green", alpha=0.20, label="AOI x range")
    ax.axvline(aoi["x_min"], color="green", lw=1.2, ls="--")
    ax.axvline(aoi["x_max"], color="green", lw=1.2, ls="--")
    ax.set_xlabel("GazeDirectionX"); ax.set_ylabel("Density")
    ax.set_title("Horizontal gaze distribution")
    ax.legend(fontsize=7)

    # BL: 2D scatter
    ax = axes[1, 0]
    # Down-sample for speed
    idx = np.random.choice(len(all_y), min(5000, len(all_y)), replace=False)
    screen_mask = np.array([1 if r["ET_IntersectionObjectIndex"] == "1"
                            else 0 for r in rows
                            if not (np.isnan(r["ET_GazeDirectionX"])
                                    or np.isnan(r["ET_GazeDirectionY"]))])
    ax.scatter(np.array(all_x)[idx], np.array(all_y)[idx],
               c=screen_mask[idx], cmap="coolwarm", s=3, alpha=0.4,
               vmin=0, vmax=1)
    rect = mpatches.FancyBboxPatch(
        (aoi["x_min"], aoi["y_min"]),
        aoi["x_max"] - aoi["x_min"], aoi["y_max"] - aoi["y_min"],
        boxstyle="square,pad=0", linewidth=1.8,
        edgecolor="orange", facecolor="none", zorder=5)
    ax.add_patch(rect)
    ax.set_xlabel("GazeDirectionX"); ax.set_ylabel("GazeDirectionY")
    ax.set_title("2-D gaze distribution  (blue=screen hit, red=miss)")

    # BR: time-series
    ax = axes[1, 1]
    ts_arr = np.array(ts_all) / 1000   # -> seconds
    ax.plot(ts_arr, gdir_y_all, lw=0.4, color="#888888", alpha=0.6)
    ax.axhspan(aoi["y_min"], aoi["y_max"], color="orange", alpha=0.18, label="AOI y band")
    # Mark glance onsets
    glance_starts_s = [g["Start_ms"] / 1000 for g in glances]
    for gs in glance_starts_s:
        ax.axvline(gs, color="darkorange", lw=0.8, alpha=0.7)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("GazeDirectionY")
    ax.set_title(f"GazeDirectionY over time  ({len(glances)} glances detected)")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  Calibration plot: {os.path.basename(out_path)}")


# ---------------------------------------------------------------------------
# Per-session pipeline
# ---------------------------------------------------------------------------

def process_session(csv_path, aoi, min_dur_ms=MIN_DUR_MS,
                    gap_merge_ms=GAP_MERGE_MS, plot=True):
    base   = os.path.splitext(csv_path)[0]
    label  = os.path.basename(base)
    name   = aoi["name"]
    print(f"\n  {label}")

    rows = load_gaze_data(csv_path)
    calibrate(rows, print_output=True)

    classify_aoi(rows, aoi)
    n_in = sum(r["in_aoi"] for r in rows)
    print(f"\n  Rows inside AOI: {n_in:,} / {len(rows):,} "
          f"({100*n_in/len(rows):.1f}%)")

    glances = detect_glances(rows, min_dur_ms=min_dur_ms,
                             gap_merge_ms=gap_merge_ms)
    print(f"  Glances detected: {len(glances)}  "
          f"(>= {min_dur_ms} ms,  gap merge <= {gap_merge_ms} ms)")

    if glances:
        durs = [g["Duration_ms"] for g in glances]
        print(f"  Duration  min={min(durs):.0f} ms  "
              f"median={np.median(durs):.0f} ms  "
              f"max={max(durs):.0f} ms")
        dt_count = sum(g["Has_Distraction_Task"] for g in glances)
        print(f"  Glances overlapping distraction task: {dt_count}")

    # Save glance table
    glance_csv = f"{base}_glances_{name}.csv"
    if glances:
        with open(glance_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(glances[0].keys()))
            writer.writeheader()
            writer.writerows(glances)
        print(f"  Saved: {os.path.basename(glance_csv)}")
    else:
        print("  No glances to save.")

    # Diagnostic plot
    if plot:
        plot_path = f"{base}_aoi_calibration_{name}.png"
        plot_calibration(rows, aoi, glances, plot_path)

    return glances


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
    SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")

    SESSIONS = [
        ("TP1", "001_TP1_ConceptB_260414_simplified.csv"),
        ("TP1", "002_TP1_Baseline_260414_simplified.csv"),
        ("TP1", "003_TP1_ConceptA_260414_simplified.csv"),
        ("TP3", "001_TP3_conceptB_260415_simplified.csv"),
        ("TP3", "002_TP3_baseline_260415_simplified.csv"),
        ("TP3", "003_TP3_conceptA_260415_simplified.csv"),
        ("TP6", "001_TP6_baseline_260416_simplified.csv"),
        ("TP6", "002_TP6_conceptA_260416_simplified.csv"),
        ("TP6", "003_TP6_conceptB_260414_simplified.csv"),
    ]

    # Choose preset: "full_screen" or "bottom_screen"
    # Override any threshold by passing e.g. dict(**AOI_PRESETS["bottom_screen"], y_max=-0.12)
    AOI = AOI_PRESETS["bottom_screen"]

    for tp, fname in SESSIONS:
        csv_path = os.path.join(SIMP_DIR, tp, fname)
        if not os.path.exists(csv_path):
            print(f"  SKIP (not found): {csv_path}")
            continue
        print(f"\n{'='*60}")
        print(f"{tp} / {fname}")
        print(f"{'='*60}")
        process_session(csv_path, AOI,
                        min_dur_ms=MIN_DUR_MS,
                        gap_merge_ms=GAP_MERGE_MS,
                        plot=True)

    print("\nAll done.")
