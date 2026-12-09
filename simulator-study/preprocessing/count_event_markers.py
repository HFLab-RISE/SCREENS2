"""
count_event_markers.py

Counts hard-brake, hard-decel, and evasive-steer events per condition,
using the same traces, thresholds, and exclusions as
GROUP_speed_brake_profile_alldrives_dist_complete.png

Prints:
  - Summary count table (event type × condition)
  - Per-event-type list of which TPs contributed at least one event
  - Per-TP breakdown so you can see which specific participants fire
"""

import csv, os, re
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ── Mirror the exact settings from plot_speed_brake_allTP.py ─────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

N_RESAMPLE        = 100
N_INTERSECTIONS   = 10
MIN_GAP           = 10
HARD_BRAKE_THRESH    = 0.5
DECEL_G_THRESH       = 0.3
EVASIVE_STEER_THRESH = 40.0

GROUP_EXCLUDE = {"TP5", "TP8"}
BAD_SEGMENTS  = {
    (16, "Concept B"): {0},
    (18, "Concept B"): {0},
}

PHASE_COL  = "Driving_Phase"
PHASES     = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
COND_ORDER = ["Baseline", "Concept B", "Concept A"]

# ── Helpers (identical to main script) ───────────────────────────────────────
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]

def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None

def find_segments(phases, min_gap=MIN_GAP):
    raw, in_seg = [], False; seg_start = 0
    for i, p in enumerate(phases):
        if p in ("0","1","2") and not in_seg:
            in_seg = True; seg_start = i
        elif p == "3" and in_seg:
            raw.append((seg_start, i-1)); in_seg = False
    if in_seg:
        raw.append((seg_start, len(phases)-1))
    if not raw: return []
    merged = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    while merged and set(phases[merged[0][0]:merged[0][1]+1]) <= {"0"}:
        merged.pop(0)
    return merged

def trim_segments(segs):
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1]-segs[0][0] <= segs[-1][1]-segs[-1][0]:
            segs = segs[1:]
        else:
            segs = segs[:-1]
    return segs

def load_risky_intersections(path, tp_num):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tp"): continue
            parts = line.split(";")
            try:
                if int(parts[0]) != tp_num: continue
                ts = datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
                rows.append((ts, int(parts[1])))
            except (ValueError, IndexError): continue
    if not rows: return []
    rows.sort(key=lambda r: r[0])
    sessions, current = [], [rows[0]]
    for i in range(1, len(rows)):
        gap = (rows[i][0] - rows[i-1][0]).total_seconds()
        if gap > 300:
            sessions.append([r[1] for r in current]); current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions

def load_session(filepath):
    ts_l, vx_l, vy_l, vz_l, br_l, th_l, st_l, ph_l = [], [], [], [], [], [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_l.append(float(row["Timestamp_ms"]))
                vx_l.append(float(row["Velocity_X"]))
                vy_l.append(float(row["Velocity_Y"]))
                vz_l.append(float(row["Velocity_Z"]))
                br_l.append(float(row["Brake_Pedal"]))
                th_l.append(float(row["Throttle_Pedal"]))
                st_l.append(float(row["Steering_Wheel_Angle"]))
                ph_l.append(row[PHASE_COL])
            except (ValueError, KeyError): continue
    ts       = np.array(ts_l, dtype=float)
    speed    = np.sqrt(np.array(vx_l)**2 + np.array(vy_l)**2 + np.array(vz_l)**2) * 3.6
    brake    = np.array(br_l)
    throttle = np.array(th_l)
    steering = np.array(st_l)
    phase    = np.array(ph_l)
    return ts, speed, brake, throttle, steering, phase

def build_traces(filepath, risk_flags, n_resample=N_RESAMPLE, skip_seg_indices=None):
    ts, speed, brake, throttle, steering, phase = load_session(filepath)
    segs = trim_segments(find_segments(phase))
    metric_arrays = {"speed_kmh": speed, "brake": brake,
                     "throttle": throttle, "steering": steering}
    traces = []
    phase_durs  = {ph_id: [] for ph_id in PHASES}
    phase_dists = {ph_id: [] for ph_id in PHASES}

    for seg_idx, (s, e) in enumerate(segs):
        if skip_seg_indices and seg_idx in skip_seg_indices: continue
        if seg_idx >= len(risk_flags) or risk_flags[seg_idx] != 1: continue
        phase_data = {}
        phase_dur  = {}
        phase_dist = {}
        for ph_id in PHASES:
            idx = np.array([i for i in range(s, e+1) if phase[i] == str(ph_id)])
            if len(idx) < 2:
                phase_data[ph_id] = None
            else:
                t_ph  = ts[idx]
                dur_s = (t_ph[-1] - t_ph[0]) / 1000.0
                phase_dur[ph_id] = dur_s
                x_norm = np.linspace(0, 1, n_resample)
                spd_ms = speed[idx] / 3.6
                dt_s   = np.diff(t_ph / 1000.0)
                cum_d  = np.concatenate([[0.0], np.cumsum(spd_ms[:-1] * dt_s)])
                total_d = float(cum_d[-1])
                phase_dist[ph_id] = total_d
                t_rel = (t_ph - t_ph[0]) / (t_ph[-1] - t_ph[0] + 1e-9)
                d_rel = (cum_d / total_d) if total_d > 1.0 else t_rel
                phase_data[ph_id] = {k: np.interp(x_norm, d_rel, arr[idx])
                                      for k, arr in metric_arrays.items()}
        if any(v is None for v in phase_data.values()): continue
        trace = {k: np.concatenate([phase_data[ph_id][k] for ph_id in sorted(PHASES)])
                 for k in metric_arrays}
        traces.append(trace)
        for ph_id in PHASES:
            phase_durs[ph_id].append(phase_dur[ph_id])
            phase_dists[ph_id].append(phase_dist[ph_id])
    return traces, phase_durs, phase_dists

# ── Event detection (identical to main script) ────────────────────────────────
def brake_onsets(y_brake):
    above = (y_brake >= HARD_BRAKE_THRESH).astype(int)
    return np.where(np.diff(above) == 1)[0] + 1

def decel_onsets(y_speed_kmh, x_full):
    win = 5; half = win // 2
    spd_ms  = y_speed_kmh / 3.6
    spd_sm  = np.convolve(spd_ms, np.ones(win)/win, mode="same")
    spd_sm[:half]  = spd_ms[:half]
    spd_sm[-half:] = spd_ms[-half:]
    dt_full = np.diff(x_full)
    dt_safe = np.where(dt_full > 0, dt_full, np.inf)
    dspd    = np.diff(spd_sm)
    decel_g = (dspd / dt_safe) / 9.81
    for bi in [N_RESAMPLE-1, 2*N_RESAMPLE-1]:
        if bi < len(decel_g): decel_g[bi] = 0.0
    decel_g[:half]  = 0.0
    decel_g[-half:] = 0.0
    hard = (decel_g < -DECEL_G_THRESH).astype(int)
    return np.where(np.diff(hard) == 1)[0] + 1

def steer_evade_onsets(y_steering, x_full):
    win = 5; half = win // 2
    st_sm = np.convolve(y_steering, np.ones(win)/win, mode="same")
    st_sm[:half]  = y_steering[:half]
    st_sm[-half:] = y_steering[-half:]
    dt_full = np.diff(x_full)
    dt_safe = np.where(dt_full > 0, dt_full, np.inf)
    rate    = np.diff(st_sm) / dt_safe
    for bi in [N_RESAMPLE-1, 2*N_RESAMPLE-1]:
        if bi < len(rate): rate[bi] = 0.0
    rate[:half]  = 0.0
    rate[-half:] = 0.0
    left_hard  = (rate >  EVASIVE_STEER_THRESH).astype(int)
    right_hard = (rate < -EVASIVE_STEER_THRESH).astype(int)
    return (np.where(np.diff(left_hard)  == 1)[0] + 1,
            np.where(np.diff(right_hard) == 1)[0] + 1)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    # Pass 1: build traces (same as main script)
    global_phase_durs  = {ph_id: [] for ph_id in PHASES}
    global_phase_dists = {ph_id: [] for ph_id in PHASES}
    all_tp_cond_traces = {}

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)
        cond_traces    = {}
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"),
                                              key=lambda p: _nat_key(p.name))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_traces: continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            skip_segs  = BAD_SEGMENTS.get((tp_num, cond), set())
            traces, phase_durs, phase_dists = build_traces(
                str(fp), risk_flags, skip_seg_indices=skip_segs)
            if traces:
                cond_traces[cond] = traces
                for ph_id in PHASES:
                    global_phase_durs[ph_id].extend(phase_durs[ph_id])
                    global_phase_dists[ph_id].extend(phase_dists[ph_id])
        if cond_traces:
            all_tp_cond_traces[tp_dir.name] = cond_traces

    # Build time-based x_full (used for detection, same as main script)
    mean_dur = {ph_id: float(np.mean(global_phase_durs[ph_id])) for ph_id in PHASES}
    x_bounds = [0.0]
    for ph_id in sorted(PHASES):
        x_bounds.append(x_bounds[-1] + mean_dur[ph_id])
    x_full = np.concatenate([np.linspace(x_bounds[ph_id], x_bounds[ph_id+1], N_RESAMPLE)
                              for ph_id in sorted(PHASES)])

    # Complete TPs only (same filter as _complete figure)
    complete_tp_names = [tp for tp, cd in all_tp_cond_traces.items()
                         if all(c in cd for c in COND_ORDER)
                         and tp not in GROUP_EXCLUDE]

    # ── Count events ─────────────────────────────────────────────────────────
    # Structure: {event_type: {cond: {"count": int, "tps": [tp_str, ...]}}}
    EVENT_TYPES = ["Hard decel", "Hard brake", "Evasive steer LEFT", "Evasive steer RIGHT"]
    counts = {ev: {c: {"count": 0, "tps": []} for c in COND_ORDER}
              for ev in EVENT_TYPES}

    # Per-TP breakdown: {tp: {cond: {event_type: count}}}
    tp_breakdown = {tp: {c: {ev: 0 for ev in EVENT_TYPES} for c in COND_ORDER}
                    for tp in complete_tp_names}

    for tp_name in complete_tp_names:
        tp_short = tp_name.replace("TP", "")
        for cond in COND_ORDER:
            traces = all_tp_cond_traces[tp_name].get(cond, [])
            for tr in traces:
                y_brake   = tr["brake"]
                y_speed   = tr["speed_kmh"]
                y_steer   = tr["steering"]

                # Hard brake
                n = brake_onsets(y_brake).size
                if n:
                    counts["Hard brake"][cond]["count"] += n
                    counts["Hard brake"][cond]["tps"].append(tp_short)
                    tp_breakdown[tp_name][cond]["Hard brake"] += n

                # Hard decel
                n = decel_onsets(y_speed, x_full).size
                if n:
                    counts["Hard decel"][cond]["count"] += n
                    counts["Hard decel"][cond]["tps"].append(tp_short)
                    tp_breakdown[tp_name][cond]["Hard decel"] += n

                # Evasive steer
                l_ons, r_ons = steer_evade_onsets(y_steer, x_full)
                if l_ons.size:
                    counts["Evasive steer LEFT"][cond]["count"] += l_ons.size
                    counts["Evasive steer LEFT"][cond]["tps"].append(tp_short)
                    tp_breakdown[tp_name][cond]["Evasive steer LEFT"] += l_ons.size
                if r_ons.size:
                    counts["Evasive steer RIGHT"][cond]["count"] += r_ons.size
                    counts["Evasive steer RIGHT"][cond]["tps"].append(tp_short)
                    tp_breakdown[tp_name][cond]["Evasive steer RIGHT"] += r_ons.size

    # ── Print summary table ───────────────────────────────────────────────────
    n_complete = len(complete_tp_names)
    n_drives   = {c: sum(len(all_tp_cond_traces[tp].get(c, []))
                         for tp in complete_tp_names)
                  for c in COND_ORDER}

    print()
    print(f"Event counts — RISKY intersections, complete TPs only  "
          f"(N={n_complete} TPs: {', '.join(complete_tp_names)})")
    print(f"Excluded: GROUP_EXCLUDE={GROUP_EXCLUDE}  |  "
          f"BAD_SEGMENTS: TP16/TP18 ConceptB Seg0")
    print(f"Thresholds:  brake >= {HARD_BRAKE_THRESH} pedal  |  "
          f"decel >= {DECEL_G_THRESH} g  |  steer rate >= {EVASIVE_STEER_THRESH:.0f} deg/s")
    print()

    # Header
    col_w = 22
    hdr = f"{'Event type':<26}" + "".join(
        f"{c + f' ({n_drives[c]})':<{col_w}}" for c in COND_ORDER)
    print(hdr)
    print("-" * (26 + col_w * len(COND_ORDER)))

    for ev in EVENT_TYPES:
        row = f"{ev:<26}"
        for c in COND_ORDER:
            n  = counts[ev][c]["count"]
            tp_list = sorted(set(counts[ev][c]["tps"]), key=lambda x: int(x))
            unique_tps = len(tp_list)
            row += f"{n:>4}  ({unique_tps} TPs){'':<{col_w - 14}}"
        print(row)

    # Totals
    print("-" * (26 + col_w * len(COND_ORDER)))
    row = f"{'TOTAL events':<26}"
    for c in COND_ORDER:
        total = sum(counts[ev][c]["count"] for ev in EVENT_TYPES)
        row += f"{total:>{col_w - 1}} "
    print(row)

    # ── Which TPs per event type ───────────────────────────────────────────────
    print()
    print("TPs contributing >= 1 event (TP number = contributes, with event count):")
    print()
    for ev in EVENT_TYPES:
        print(f"  {ev}:")
        for c in COND_ORDER:
            # unique TPs and their per-TP counts
            tp_with_counts = {}
            for tp_name in complete_tp_names:
                n = tp_breakdown[tp_name][c][ev]
                if n > 0:
                    tp_with_counts[tp_name.replace("TP","")] = n
            if tp_with_counts:
                detail = "  ".join(
                    f"TP{k}({v})" for k, v in
                    sorted(tp_with_counts.items(), key=lambda x: int(x[0]))
                )
            else:
                detail = "(none)"
            print(f"    {c:<12}: {detail}")
        print()

    # ── Per-TP table ───────────────────────────────────────────────────────────
    print()
    print("Per-TP event count breakdown (sum across all risky intersections in that condition):")
    print()
    ev_short = {"Hard decel": "Dec", "Hard brake": "Brk",
                "Evasive steer LEFT": "StL", "Evasive steer RIGHT": "StR"}
    sub_hdr = "  ".join(f"{ev_short[ev]}" for ev in EVENT_TYPES)

    hdr2 = f"{'TP':<5}" + "".join(
        f"  {c:<18}" for c in COND_ORDER)
    print(hdr2)
    sub = f"{'':5}" + "".join(
        f"  {sub_hdr:<18}" for _ in COND_ORDER)
    print(sub)
    print("-" * (5 + 20 * len(COND_ORDER)))

    for tp_name in complete_tp_names:
        tp_short = tp_name.replace("TP", "")
        row = f"{tp_short:<5}"
        for c in COND_ORDER:
            vals = "  ".join(
                f"{tp_breakdown[tp_name][c][ev]:>3}" for ev in EVENT_TYPES)
            row += f"  {vals:<18}"
        print(row)


if __name__ == "__main__":
    main()
