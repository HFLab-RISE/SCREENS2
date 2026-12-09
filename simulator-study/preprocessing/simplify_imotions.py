"""
simplify_imotions.py
Reads an iMotions CSV and produces a simplified CSV with selected columns.

- Only eye-tracking rows are kept (60 Hz).
- LSL_risk and LSL_SIM data are matched to the nearest ET row by timestamp
  (nearest-neighbour over the whole recording).
- Pure LSL-only rows are dropped.
- Distraction task events are matched to the nearest ET row by WorldClock_ET
  (real wall-clock UTC), then written to the Event_Marker column.

Column indices are resolved from the iMotions data header row at runtime, so
the script handles different iMotions export layouts (e.g. TP1 = 305 cols,
TP3+ = 309 cols) without any manual mapping.

Output columns
--------------
 1  Row
 2  Timestamp_ms                      iMotions sync timestamp (ms)
 3  WorldClock_ET                     Smart Eye Pro real-time clock (100 ns ticks since 1601-01-01)
 4  Event_Marker                      "Distraction task" when a distraction task event falls on this row
 5  ET_IntersectionObjectIndex        Index of simulator object the binocular gaze ray hits
 6  ET_EstimatedIntersection_ObjectIndex  Same, model-based fallback when direct tracking fails
 7  ET_GazeDirectionQuality           Quality score for binocular gaze direction (0-1)
 8  ET_GazeDirectionX                 Binocular gaze direction unit vector X (head frame)
 9  ET_GazeDirectionY                 Binocular gaze direction unit vector Y (head frame)
10  ET_GazeDirectionZ                 Binocular gaze direction unit vector Z (head frame)
11  ET_GazeHeading                    Horizontal gaze angle in world frame (radians)
12  ET_GazePitch                      Vertical gaze angle in world frame (radians)
13  ET_HeadHeading                    Horizontal head orientation in world frame (radians)
14  ET_HeadPitch                      Vertical head orientation in world frame (radians)
15  ET_Gaze3DQuality
16  ET_Distance3D                     Binocular vergence distance to 3-D fixation point (metres)
17  ET_Gaze3DX                        3-D fixation point X in world space (metres, binocular vergence)
18  ET_Gaze3DY                        3-D fixation point Y in world space (metres)
19  ET_Gaze3DZ                        3-D fixation point Z in world space (metres)
20  ET_PupilDiameter
17  ET_PupilDiameterQuality
18  ET_EyelidOpening
19  ET_EyelidOpeningQuality
20  Risk_Level
21  Driving_Phase
22  Driver_Distracted
23  Throttle_Pedal
24  Brake_Pedal
25  Steering_Wheel_Angle
26  Position_X
27  Position_Y
28  Position_Z
29  Velocity_X
30  Velocity_Y
31  Velocity_Z
32  Eyes_On_Road
33  Gaze_Velocity
34  Gaze_Acceleration
35  Fixation_Index
36  Saccade_Index
37  Saccade_Amplitude
38  Saccade_Peak_Velocity
39  Saccade_Peak_Acceleration
40  Saccade_Peak_Deceleration
41  Saccade_Direction
"""

import csv
import datetime
import os
import bisect


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Sweden in April = CEST = UTC+2
TZ_OFFSET = datetime.timedelta(hours=2)
_FILETIME_EPOCH = datetime.datetime(1601, 1, 1)

# iMotions timestamp is always at column index 1
_TS_COL = 1

OUTPUT_HEADER = [
    "Row", "Timestamp_ms", "WorldClock_ET", "Event_Marker",
    "ET_IntersectionObjectIndex", "ET_EstimatedIntersection_ObjectIndex",
    "ET_GazeDirectionQuality",
    "ET_GazeDirectionX", "ET_GazeDirectionY", "ET_GazeDirectionZ",
    "ET_GazeHeading", "ET_GazePitch",
    "ET_HeadHeading", "ET_HeadPitch",
    "ET_Gaze3DQuality",
    "ET_Distance3D",
    "ET_Gaze3DX", "ET_Gaze3DY", "ET_Gaze3DZ",
    "ET_PupilDiameter", "ET_PupilDiameterQuality",
    "ET_EyelidOpening", "ET_EyelidOpeningQuality",
    "Risk_Level", "Driving_Phase", "Driver_Distracted",
    "Throttle_Pedal", "Brake_Pedal", "Steering_Wheel_Angle",
    "Position_X", "Position_Y", "Position_Z",
    "Velocity_X", "Velocity_Y", "Velocity_Z",
    "Eyes_On_Road",
    "Gaze_Velocity", "Gaze_Acceleration",
    "Fixation_Index",
    "Saccade_Index", "Saccade_Amplitude",
    "Saccade_Peak_Velocity", "Saccade_Peak_Acceleration",
    "Saccade_Peak_Deceleration", "Saccade_Direction",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get(parts, col_idx):
    """Safe column access; returns '' if out of range or col_idx is None."""
    if col_idx is None or col_idx >= len(parts):
        return ""
    return parts[col_idx]


def _nearest_idx(sorted_ts, query_ts):
    """Index of the element in sorted_ts closest to query_ts."""
    if not sorted_ts:
        return None
    pos = bisect.bisect_left(sorted_ts, query_ts)
    if pos == 0:
        return 0
    if pos == len(sorted_ts):
        return len(sorted_ts) - 1
    before = pos - 1
    if sorted_ts[pos] - query_ts < query_ts - sorted_ts[before]:
        return pos
    return before


def _resolve_cols(header_line):
    """
    Parse the iMotions data header row and return a dict of column indices.
    Works regardless of how many extra columns the export contains.
    EventSource columns have duplicate names, so they are derived from the
    position of their neighbouring uniquely-named columns.
    """
    cols = header_line.rstrip("\r\n").split(",")
    first = {}  # name -> first occurrence index
    for i, c in enumerate(cols):
        if c not in first:
            first[c] = i

    def idx(name):
        return first.get(name)  # None if absent

    gaze_left  = idx("ET_GazeLeftx")
    risk_level = idx("risk_level")

    if gaze_left is None:
        raise ValueError("Column 'ET_GazeLeftx' not found -- is this an iMotions CSV?")

    # LSL_Risk and LSL_SIM may be absent in some sessions; derived indices are
    # set to None and will produce empty strings in output.
    if risk_level is None:
        print("  WARNING: 'risk_level' not found -- LSL_Risk stream absent; "
              "Risk_Level / Driving_Phase / Driver_Distracted will be empty")

    col = {
        # EventSource columns (no unique name -- derived from neighbours)
        "ET_EVENTSOURCE":       gaze_left - 1,
        "ET_GAZE_PRESENT":      gaze_left,           # ET_GazeLeftx
        "LSL_RISK_EVENTSOURCE": (risk_level - 2) if risk_level is not None else None,
        "LSL_SIM_EVENTSOURCE":  (risk_level + 3) if risk_level is not None else None,
        # ET columns
        "ET_RealTimeClock":             idx("ET_RealTimeClock"),
        "ET_IntersectionObjectIndex":   idx("ET_IntersectionObjectIndex"),
        "ET_EstimatedIntersection_ObjectIndex": idx("ET_EstimatedIntersection_ObjectIndex"),
        "ET_GazeDirectionQuality":      idx("ET_GazeDirectionQuality"),
        "ET_GazeDirectionX":            idx("ET_GazeDirectionX"),
        "ET_GazeDirectionY":            idx("ET_GazeDirectionY"),
        "ET_GazeDirectionZ":            idx("ET_GazeDirectionZ"),
        "ET_GazeHeading":               idx("ET_GazeHeading"),
        "ET_GazePitch":                 idx("ET_GazePitch"),
        "ET_HeadHeading":               idx("ET_HeadHeading"),
        "ET_HeadPitch":                 idx("ET_HeadPitch"),
        "ET_Gaze3DQuality":             idx("ET_Gaze3DQuality"),
        "ET_Distance3D":                idx("ET_Distance3D"),
        "ET_Gaze3DX":                   idx("ET_Gaze3DX"),
        "ET_Gaze3DY":                   idx("ET_Gaze3DY"),
        "ET_Gaze3DZ":                   idx("ET_Gaze3DZ"),
        "ET_EyelidOpening":             idx("ET_EyelidOpening"),
        "ET_EyelidOpeningQuality":      idx("ET_EyelidOpeningQuality"),
        "ET_PupilDiameter":             idx("ET_PupilDiameter"),
        "ET_PupilDiameterQuality":      idx("ET_PupilDiameterQuality"),
        # LSL_risk columns (relative to risk_level; None if stream absent)
        "risk_level":        risk_level,
        "driving_phase":     (risk_level + 1) if risk_level is not None else None,
        "driver_distracted": (risk_level + 2) if risk_level is not None else None,
        # LSL_SIM columns
        "throttle_pedal":   idx("frame.ego.throttle_pedal"),
        "brake_pedal":      idx("frame.ego.brake_pedal"),
        "steering_wheel":   idx("frame.ego.steering_wheel_angle"),
        "position_x":       idx("frame.ego.actor.position.0"),
        "position_y":       idx("frame.ego.actor.position.1"),
        "position_z":       idx("frame.ego.actor.position.2"),
        "velocity_x":       idx("frame.ego.actor.velocity_vector.0"),
        "velocity_y":       idx("frame.ego.actor.velocity_vector.1"),
        "velocity_z":       idx("frame.ego.actor.velocity_vector.2"),
        "eyes_on_road":     idx("frame.eye_tracking.eyes_on_road"),
        # IVT columns
        "Gaze Velocity":             idx("Gaze Velocity"),
        "Gaze Acceleration":         idx("Gaze Acceleration"),
        "Fixation Index":            idx("Fixation Index"),
        "Saccade Index":             idx("Saccade Index"),
        "Saccade Amplitude":         idx("Saccade Amplitude"),
        "Saccade Peak Velocity":     idx("Saccade Peak Velocity"),
        "Saccade Peak Acceleration": idx("Saccade Peak Acceleration"),
        "Saccade Peak Deceleration": idx("Saccade Peak Deceleration"),
        "Saccade Direction":         idx("Saccade Direction"),
    }

    # Report any ET columns that couldn't be found (LSL absence already reported above)
    et_missing = [k for k, v in col.items()
                  if v is None and k not in
                  ("LSL_RISK_EVENTSOURCE", "LSL_SIM_EVENTSOURCE",
                   "risk_level", "driving_phase", "driver_distracted")]
    if et_missing:
        print(f"  WARNING: ET columns not found in header: {et_missing}")

    return col


def load_distraction_ticks(txt_path):
    """
    Parse a distraction task timestamp file.
    Each line: YYYY-MM-DD HH:MM:SS.fff  (local CEST time)
    Returns a sorted list of UTC Windows FILETIME ticks (100 ns since 1601-01-01).
    """
    ticks = []
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                dt_local = datetime.datetime.strptime(line, "%Y-%m-%d %H:%M:%S.%f")
                dt_utc   = dt_local - TZ_OFFSET
                t = int((dt_utc - _FILETIME_EPOCH).total_seconds() * 1e7)
                ticks.append(t)
            except ValueError:
                pass
    return sorted(ticks)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_file(input_path, output_path, distraction_ticks=None):
    print(f"Processing: {os.path.basename(input_path)}")

    # ------------------------------------------------------------------
    # Pass 1: read every data row; split into ET, LSL_risk, LSL_SIM
    # ------------------------------------------------------------------
    et_rows       = []   # list of (timestamp_ms, original_parts)
    lsl_risk_rows = []
    lsl_sim_rows  = []

    data_started = False
    col = None  # set after reading the header line

    with open(input_path, "r", encoding="utf-8-sig", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("#DATA"):
                data_started = True
                continue
            if not data_started:
                continue
            if col is None:
                col = _resolve_cols(line)
                continue

            parts = line.split(",")

            try:
                ts = float(parts[_TS_COL])
            except (IndexError, ValueError):
                continue

            is_et = (
                _get(parts, col["ET_EVENTSOURCE"]) == "1"
                and _get(parts, col["ET_GAZE_PRESENT"]) not in ("", "NaN", "nan")
            )
            is_risk = _get(parts, col["LSL_RISK_EVENTSOURCE"]) == "1"
            is_sim  = _get(parts, col["LSL_SIM_EVENTSOURCE"]) == "1"

            if is_et:
                et_rows.append((ts, parts))
            if is_risk:
                lsl_risk_rows.append((ts, parts))
            if is_sim:
                lsl_sim_rows.append((ts, parts))

    print(f"  ET rows: {len(et_rows)}, LSL_risk: {len(lsl_risk_rows)}, LSL_SIM: {len(lsl_sim_rows)}")

    if not et_rows:
        print("  No ET rows found -- skipping.")
        return

    # Sorted timestamp lists for nearest-neighbour lookup (LSL streams)
    risk_ts = [r[0] for r in lsl_risk_rows]
    sim_ts  = [r[0] for r in lsl_sim_rows]

    # ------------------------------------------------------------------
    # Match distraction task events to ET rows via WorldClock_ET
    # ------------------------------------------------------------------
    marked_et_indices = set()  # 0-based indices into et_rows

    if distraction_ticks:
        valid_clocks = []
        for i, (ts, parts) in enumerate(et_rows):
            wc_str = _get(parts, col["ET_RealTimeClock"])
            try:
                valid_clocks.append((int(wc_str), i))
            except (ValueError, TypeError):
                pass

        if valid_clocks:
            clock_vals    = [vc[0] for vc in valid_clocks]
            session_start = clock_vals[0]
            session_end   = clock_vals[-1]
            tolerance     = 30 * int(1e7)   # 30 s in 100 ns ticks

            placed = 0
            for dt_tick in distraction_ticks:
                if dt_tick < session_start - tolerance or dt_tick > session_end + tolerance:
                    continue
                idx = _nearest_idx(clock_vals, dt_tick)
                marked_et_indices.add(valid_clocks[idx][1])
                placed += 1

            print(f"  Distraction task markers placed: {placed} "
                  f"(of {len(distraction_ticks)} total events in file)")
        else:
            print("  WARNING: no valid WorldClock_ET values -- distraction markers skipped")

    # ------------------------------------------------------------------
    # Pass 2: build output rows
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(OUTPUT_HEADER)

        for row_idx, (ts, parts) in enumerate(et_rows, start=1):
            et_i = row_idx - 1  # 0-based index

            ri = _nearest_idx(risk_ts, ts)
            rparts = lsl_risk_rows[ri][1] if ri is not None else None

            si = _nearest_idx(sim_ts, ts)
            sparts = lsl_sim_rows[si][1] if si is not None else None

            def rget(key):
                return _get(rparts, col[key]) if rparts else ""

            def sget(key):
                return _get(sparts, col[key]) if sparts else ""

            event_marker = "Distraction task" if et_i in marked_et_indices else ""

            writer.writerow([
                row_idx,
                ts,
                _get(parts, col["ET_RealTimeClock"]),
                event_marker,
                _get(parts, col["ET_IntersectionObjectIndex"]),
                _get(parts, col["ET_EstimatedIntersection_ObjectIndex"]),
                _get(parts, col["ET_GazeDirectionQuality"]),
                _get(parts, col["ET_GazeDirectionX"]),
                _get(parts, col["ET_GazeDirectionY"]),
                _get(parts, col["ET_GazeDirectionZ"]),
                _get(parts, col["ET_GazeHeading"]),
                _get(parts, col["ET_GazePitch"]),
                _get(parts, col["ET_HeadHeading"]),
                _get(parts, col["ET_HeadPitch"]),
                _get(parts, col["ET_Gaze3DQuality"]),
                _get(parts, col["ET_Distance3D"]),
                _get(parts, col["ET_Gaze3DX"]),
                _get(parts, col["ET_Gaze3DY"]),
                _get(parts, col["ET_Gaze3DZ"]),
                _get(parts, col["ET_PupilDiameter"]),
                _get(parts, col["ET_PupilDiameterQuality"]),
                _get(parts, col["ET_EyelidOpening"]),
                _get(parts, col["ET_EyelidOpeningQuality"]),
                rget("risk_level"),
                rget("driving_phase"),
                rget("driver_distracted"),
                sget("throttle_pedal"),
                sget("brake_pedal"),
                sget("steering_wheel"),
                sget("position_x"),
                sget("position_y"),
                sget("position_z"),
                sget("velocity_x"),
                sget("velocity_y"),
                sget("velocity_z"),
                sget("eyes_on_road"),
                _get(parts, col["Gaze Velocity"]),
                _get(parts, col["Gaze Acceleration"]),
                _get(parts, col["Fixation Index"]),
                _get(parts, col["Saccade Index"]),
                _get(parts, col["Saccade Amplitude"]),
                _get(parts, col["Saccade Peak Velocity"]),
                _get(parts, col["Saccade Peak Acceleration"]),
                _get(parts, col["Saccade Peak Deceleration"]),
                _get(parts, col["Saccade Direction"]),
            ])

    print(f"  Saved: {output_path}")


def process_tp(tp_imotions_dir, output_dir, tp_name="", distraction_dir=""):
    """Process all session CSVs in a TP's imotions folder."""
    distraction_ticks = []
    if tp_name and distraction_dir:
        dt_path = os.path.join(distraction_dir, f"{tp_name}_distraction_tasks.txt")
        if os.path.exists(dt_path):
            distraction_ticks = load_distraction_ticks(dt_path)
            print(f"  Loaded {len(distraction_ticks)} distraction task timestamps for {tp_name}")
        else:
            print(f"  No distraction task file found for {tp_name} -- Event_Marker will be empty")

    for fname in sorted(os.listdir(tp_imotions_dir)):
        if not fname.endswith(".csv") or "ContinuousDataStream" in fname or "UsageStaticstics" in fname:
            continue
        in_path  = os.path.join(tp_imotions_dir, fname)
        out_name = os.path.splitext(fname)[0] + "_simplified.csv"
        out_path = os.path.join(output_dir, out_name)
        process_file(in_path, out_path, distraction_ticks=distraction_ticks)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BASE         = os.environ.get("SIM_STUDY_DIR", os.getcwd())
    FULL         = os.path.join(BASE, "TP data", "Full data")
    OUT_BASE     = os.path.join(BASE, "TP data", "Simplified")
    DISTRACT_DIR = os.path.join(BASE, "DistractionTaskTimestamps")

    # (tp_name, full_data_subfolder, imotions_subfolder)
    # Note: TP5's folder on disk is "TP 5" (with a space).
    # All sessions are in Sweden in April 2026 → CEST = UTC+2 throughout.
    TPS = [
        ("TP1",  "TP1",  "TP1 imotions 260414"),
        ("TP3",  "TP3",  "TP3 imotions 260415"),
        ("TP5",  "TP 5", "TP5 imotions 260416"),
        ("TP6",  "TP6",  "TP6 imotions 260416"),
        ("TP7",  "TP7",  "TP7 imotions 260420"),
        ("TP8",  "TP8",  "TP8 imotions 260421"),
        ("TP9",  "TP9",  "TP9 imotions 260421"),
        ("TP10", "TP10", "TP10 imotions 260422"),
        ("TP11", "TP11", "TP11 imotions 260422"),
        ("TP12", "TP12", "TP12 imotions 260423"),
        ("TP13", "TP13", "TP13 imotions 260423"),
        ("TP14", "TP14", "TP14 imotions 260427"),
        ("TP15", "TP15", "TP15 imotions 260427"),
        ("TP16", "TP16", "TP16 imotions 260428"),
        ("TP17", "TP17", "TP17 imotions 260428"),
        ("TP18", "TP18", "TP18 imotions 260429"),
    ]

    for tp, tp_folder, imotions_subdir in TPS:
        print(f"\n=== {tp} ===")
        in_dir = os.path.join(FULL, tp_folder, imotions_subdir)
        if not os.path.isdir(in_dir):
            print(f"  SKIPPING — folder not found: {in_dir}")
            continue
        process_tp(
            in_dir,
            os.path.join(OUT_BASE, tp),
            tp_name=tp,
            distraction_dir=DISTRACT_DIR,
        )
    print("\nAll done.")
