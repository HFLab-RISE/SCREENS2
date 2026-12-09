"""
plot_speed_brake_allTP.py

Generates two sets of figures:

1. Per-TP figures  (4 rows × 3 conditions)
   · Thin lines  = individual risky-intersection traces
   · Bold line   = TP mean
   · ▲ / ▼ markers = hard-brake / hard-decel onsets
   → TP data/Simplified/TP{n}/TP{n}_speed_brake_profile.png

2. Group-level figure  (4 rows × 3 conditions)
   · Thin lines  = per-TP condition means  (inter-TP variability)
   · Bold line   = grand mean across TPs
   · ▲ / ▼ markers on grand mean traces
   → TP data/Simplified/GROUP_speed_brake_profile.png

X-axis : mean phase duration (s) pooled across ALL TPs and conditions,
         so every figure shares the same temporal scale.
"""

import csv
import os
import re
import numpy as np
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
OUT_DIR   = os.path.join(SIMP_DIR, "Speed_Brake_Profiles")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

# ── Parameters ────────────────────────────────────────────────────────────────
N_RESAMPLE        = 100
N_INTERSECTIONS   = 10
MIN_GAP           = 10
HARD_BRAKE_THRESH       = 0.5   # brake pedal ≈ −0.3 g (75% agreement with decel criterion)
DECEL_G_THRESH          = 0.3   # deceleration threshold in g for speed markers
EVASIVE_STEER_THRESH    = 40.0  # road-wheel angle rate (°/s) for evasive manoeuvre marker
THROTTLE_OFF_THRESH     = 0.0   # pedal must be exactly 0 (foot fully off throttle)
THROTTLE_OFF_MIN_MS     = 200   # zero-run must last at least this long (raw ms)

# TPs excluded from GROUP-level figures (per-TP figures still generated)
GROUP_EXCLUDE = {"TP5", "TP8"}   # TP5/TP8: very low Planning-phase speed (crawl behaviour)

# Individual bad segments to skip — (tp_num, condition): {seg_indices, ...}
# These are session-start artefacts: throttle linearly ramps to 1.0 across an
# anomalously long pre-planning phase (~763–910 m vs 214 m mean).
BAD_SEGMENTS = {
    (16, "Concept B"): {0},   # TP16 ConceptB Seg0: throttle ramp artefact
    (18, "Concept B"): {0},   # TP18 ConceptB Seg0: throttle ramp artefact
}

PHASE_COL = "Driving_Phase"
PHASES    = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}

PHASE_COLORS = {
    0: "#d6ecd2",   # dim green
    1: "#fdf3cc",   # dim yellow
    2: "#fad4d4",   # dim red
}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#555555",
    "Concept B": "#4878CF",
    "Concept A": "#e06800",
}

METRICS = [
    ("speed_kmh", "Speed (km/h)",                     True),
    ("brake",     "Brake pedal",                       True),
    ("throttle",  "Throttle pedal",                    True),
    ("steering",  "Road wheel angle (°, +left/−right)", False),
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


def find_segments(phases, min_gap=MIN_GAP):
    raw, in_seg = [], False; seg_start = 0
    for i, p in enumerate(phases):
        if p in ("0", "1", "2") and not in_seg:
            in_seg = True; seg_start = i
        elif p == "3" and in_seg:
            raw.append((seg_start, i - 1)); in_seg = False
    if in_seg:
        raw.append((seg_start, len(phases) - 1))
    if not raw:
        return []
    merged = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    while merged and set(phases[merged[0][0]:merged[0][1] + 1]) <= {"0"}:
        merged.pop(0)
    return merged


def trim_segments(segs):
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
            segs = segs[1:]
        else:
            segs = segs[:-1]
    return segs


def load_risky_intersections(path, tp_num):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tp"):
                continue
            parts = line.split(";")
            try:
                if int(parts[0]) != tp_num:
                    continue
                ts = datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
                rows.append((ts, int(parts[1])))
            except (ValueError, IndexError):
                continue
    if not rows:
        return []
    rows.sort(key=lambda r: r[0])
    sessions, current = [], [rows[0]]
    for i in range(1, len(rows)):
        gap = (rows[i][0] - rows[i - 1][0]).total_seconds()
        if gap > 300:
            sessions.append([r[1] for r in current]); current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions


def load_session(filepath):
    ts_list, vx, vy, vz, br_list, th_list, st_list, ph_list = \
        [], [], [], [], [], [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                vx.append(float(row["Velocity_X"]))
                vy.append(float(row["Velocity_Y"]))
                vz.append(float(row["Velocity_Z"]))
                br_list.append(float(row["Brake_Pedal"]))
                th_list.append(float(row["Throttle_Pedal"]))
                st_list.append(float(row["Steering_Wheel_Angle"]))
                ph_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue
    ts       = np.array(ts_list, dtype=float)
    speed    = np.sqrt(np.array(vx)**2 + np.array(vy)**2 + np.array(vz)**2) * 3.6
    brake    = np.array(br_list)
    throttle = np.array(th_list)
    steering = np.array(st_list)
    phase    = np.array(ph_list)
    return ts, speed, brake, throttle, steering, phase


def build_traces(filepath, risk_flags, n_resample=N_RESAMPLE, skip_seg_indices=None):
    """
    Returns (traces_dist, phase_durs, phase_dists).
    traces_dist : list of {metric: array[3*n_resample]} — uniform-in-distance per phase
    phase_durs  : {ph_id: [dur_s, ...]}   — used for axis labels and time-based x_full
    phase_dists : {ph_id: [dist_m, ...]}  — used for distance x-axis
    skip_seg_indices : set of seg indices to exclude (data quality artefacts)
    """
    ts, speed, brake, throttle, steering, phase = load_session(filepath)
    segs = trim_segments(find_segments(phase))

    metric_arrays = {"speed_kmh": speed, "brake": brake,
                     "throttle": throttle, "steering": steering}
    traces_dist = []
    phase_durs  = {ph_id: [] for ph_id in PHASES}
    phase_dists = {ph_id: [] for ph_id in PHASES}

    for seg_idx, (s, e) in enumerate(segs):
        if skip_seg_indices and seg_idx in skip_seg_indices:
            continue
        if seg_idx >= len(risk_flags) or risk_flags[seg_idx] != 1:
            continue
        phase_data_d          = {}
        phase_dur             = {}
        phase_dist            = {}
        throttle_off_by_phase = {}
        for ph_id in PHASES:
            idx = np.array([i for i in range(s, e + 1)
                            if phase[i] == str(ph_id)])
            if len(idx) < 2:
                phase_data_d[ph_id]          = None
                throttle_off_by_phase[ph_id] = []
            else:
                t_ph  = ts[idx]
                dur_s = (t_ph[-1] - t_ph[0]) / 1000.0
                phase_dur[ph_id] = dur_s
                x_norm = np.linspace(0, 1, n_resample)

                # ── distance-based resampling ──────────────────────────────
                spd_ms = speed[idx] / 3.6
                dt_s   = np.diff(t_ph / 1000.0)
                cum_d  = np.concatenate([[0.0], np.cumsum(spd_ms[:-1] * dt_s)])
                total_d = float(cum_d[-1])
                phase_dist[ph_id] = total_d
                # fall back to time-norm if vehicle barely moved (e.g. stationary)
                t_rel = (t_ph - t_ph[0]) / (t_ph[-1] - t_ph[0] + 1e-9)
                d_rel = (cum_d / total_d) if total_d > 1.0 else t_rel

                # Bin-based resampling: assign each sample to a distance bin.
                # Speed uses bin-minimum so complete stops (speed=0) are visible;
                # other metrics use bin-mean.  np.interp fills any empty bins.
                bin_edges  = np.linspace(0, 1, n_resample + 1)
                x_centers  = (bin_edges[:-1] + bin_edges[1:]) / 2
                bin_idx    = np.clip(np.digitize(d_rel, bin_edges) - 1, 0, n_resample - 1)
                resampled  = {}
                for k, arr in metric_arrays.items():
                    vals = arr[idx]
                    out  = np.full(n_resample, np.nan)
                    for bi in range(n_resample):
                        m = (bin_idx == bi)
                        if np.any(m):
                            out[bi] = np.min(vals[m]) if k == 'speed_kmh' else np.mean(vals[m])
                    nans = np.isnan(out)
                    if nans.any() and (~nans).any():
                        out[nans] = np.interp(x_centers[nans], x_centers[~nans], out[~nans])
                    resampled[k] = out
                phase_data_d[ph_id] = resampled

                # ── throttle-off onsets ────────────────────────────────────
                # Detect every drop to 0 in the raw signal, then validate
                # against the resampled trace so that single-sample raw spikes
                # (which get averaged away by np.interp) don't produce orphaned
                # markers with no visible zero-crossing in the plotted line.
                thr_raw    = throttle[idx]
                thr_resamp = phase_data_d[ph_id]["throttle"]
                below      = (thr_raw <= THROTTLE_OFF_THRESH).astype(int)
                raw_ons    = np.where(np.diff(below) == 1)[0] + 1
                th_ons     = []
                for ri in raw_ons:
                    # check minimum duration of zero-run in raw time
                    rj = ri
                    while rj < len(thr_raw) and thr_raw[rj] <= THROTTLE_OFF_THRESH:
                        rj += 1
                    if (t_ph[rj - 1] - t_ph[ri]) < THROTTLE_OFF_MIN_MS:
                        continue
                    # Map to the first resampled point AT OR AFTER the onset
                    # (searchsorted avoids the pre-onset interpolation artefact
                    # that argmin can produce when x_norm spacing >> d_rel spacing)
                    ri_start = int(np.searchsorted(x_norm, d_rel[ri]))
                    ri_r = None
                    for k in range(ri_start, min(ri_start + 6, n_resample)):
                        if thr_resamp[k] <= 0.05:
                            ri_r = k
                            break
                    if ri_r is None:
                        continue
                    th_ons.append(ph_id * n_resample + ri_r)
                throttle_off_by_phase[ph_id] = th_ons

        if any(v is None for v in phase_data_d.values()):
            continue
        trace_d = {k: np.concatenate([phase_data_d[ph_id][k]
                                       for ph_id in sorted(PHASES)])
                   for k in metric_arrays}
        # pre-computed throttle-off onset indices (resampled x positions)
        trace_d["throttle_off_onsets_idx"] = np.array(
            [i for ph_id in sorted(PHASES)
             for i in throttle_off_by_phase.get(ph_id, [])], dtype=int)
        traces_dist.append(trace_d)
        for ph_id in PHASES:
            phase_durs[ph_id].append(phase_dur[ph_id])
            phase_dists[ph_id].append(phase_dist[ph_id])

    return traces_dist, phase_durs, phase_dists


def tp_mean_trace(traces):
    """Mean over a list of intersection traces → single {metric: array}."""
    if not traces:
        return None
    # skip non-numeric keys (e.g. throttle_off_onsets_idx which stores index arrays)
    metric_keys = [k for k in traces[0] if k != "throttle_off_onsets_idx"]
    return {k: np.nanmean(np.stack([tr[k] for tr in traces], axis=0), axis=0)
            for k in metric_keys}


# ── Hard-brake detection helpers ──────────────────────────────────────────────
def brake_onsets(y_brake):
    above = (y_brake >= HARD_BRAKE_THRESH).astype(int)
    return np.where(np.diff(above) == 1)[0] + 1


def steer_evade_onsets(y_steering, x_full):
    """
    Returns (left_onsets, right_onsets) — index arrays into x_full.
    Detects sudden steering inputs: |rate| > EVASIVE_STEER_THRESH (°/s).
    Left  = positive rate onset (wheel turning left).
    Right = negative rate onset (wheel turning right).
    """
    win = 5; half = win // 2
    st_sm = np.convolve(y_steering, np.ones(win) / win, mode="same")
    st_sm[:half]  = y_steering[:half]
    st_sm[-half:] = y_steering[-half:]
    dt_full  = np.diff(x_full)
    dt_safe  = np.where(dt_full > 0, dt_full, np.inf)
    rate     = np.diff(st_sm) / dt_safe          # °/s, signed
    # zero at phase boundaries and edges
    for bi in [N_RESAMPLE - 1, 2 * N_RESAMPLE - 1]:
        if bi < len(rate):
            rate[bi] = 0.0
    rate[:half]  = 0.0
    rate[-half:] = 0.0
    # Onsets: rate crosses threshold from below (absolute value)
    left_hard  = (rate >  EVASIVE_STEER_THRESH).astype(int)
    right_hard = (rate < -EVASIVE_STEER_THRESH).astype(int)
    left_ons  = np.where(np.diff(left_hard)  == 1)[0] + 1
    right_ons = np.where(np.diff(right_hard) == 1)[0] + 1
    return left_ons, right_ons


def decel_onsets(y_speed_kmh, x_full):
    win = 5; half = win // 2
    spd_ms  = y_speed_kmh / 3.6
    spd_sm  = np.convolve(spd_ms, np.ones(win) / win, mode="same")
    spd_sm[:half]  = spd_ms[:half]
    spd_sm[-half:] = spd_ms[-half:]
    dt_full = np.diff(x_full)
    dt_safe = np.where(dt_full > 0, dt_full, np.inf)
    dspd    = np.diff(spd_sm)
    decel_g = (dspd / dt_safe) / 9.81
    # zero at phase boundaries and edges
    for bi in [N_RESAMPLE - 1, 2 * N_RESAMPLE - 1]:
        if bi < len(decel_g):
            decel_g[bi] = 0.0
    decel_g[:half]  = 0.0
    decel_g[-half:] = 0.0
    hard = (decel_g < -DECEL_G_THRESH).astype(int)
    return np.where(np.diff(hard) == 1)[0] + 1



# ── Shared panel drawing ──────────────────────────────────────────────────────
def draw_panel(ax, x_full, x_bounds, metric, traces_or_means,
               color, bold_y, bold_label,
               show_individual_markers=True,
               is_leftmost=False, is_bottom=False,
               ylabel=None, clamp_zero=True,
               mean_dur=None, phase_dist_m=None,
               n_rows=4, x_full_time=None, dist_primary=False,
               throttle_off_indices=None):
    """
    Draw one panel (one cell of the grid).

    traces_or_means      : list of arrays (one per trace/TP) — thin lines
    bold_y               : array — bold mean line
    bold_label           : legend label for the bold line
    x_full_time          : time-based x array (seconds) used for rate/decel detection;
                           if None, x_full is used (works when x_full is already in seconds)
    dist_primary         : if True, show "~Xm / Ys" in x-tick labels (distance first)
    throttle_off_indices : list of int arrays, one per trace — pre-computed throttle-off
                           onset positions (resampled indices); used on the throttle panel.
    """
    is_brake_panel    = (metric == "brake")
    is_speed_panel    = (metric == "speed_kmh")
    is_steer_panel    = (metric == "steering")
    is_throttle_panel = (metric == "throttle")
    _xt = x_full_time if x_full_time is not None else x_full

    # Phase backgrounds
    for ph_id in sorted(PHASES):
        ax.axvspan(x_bounds[ph_id], x_bounds[ph_id + 1],
                   color=PHASE_COLORS[ph_id], alpha=1.0, zorder=0)
    ax.axvline(x_bounds[1], color="#888888", lw=0.8, ls="--", zorder=2)
    ax.axvline(x_bounds[2], color="#888888", lw=0.8, ls="--", zorder=2)

    if not clamp_zero:
        ax.axhline(0, color="#888888", lw=0.7, ls=":", zorder=2)

    # Hard-brake threshold line
    if is_brake_panel:
        ax.axhline(HARD_BRAKE_THRESH, color="#cc0000", lw=0.9, ls="--", zorder=2,
                   label=f"Hard brake (≥{HARD_BRAKE_THRESH} pedal, ≈−0.3 g / −2.9 m/s²)")

    # Thin background traces
    for ti, y in enumerate(traces_or_means):
        ax.plot(x_full, y, color=color, lw=0.7, alpha=0.25, zorder=3)

        if show_individual_markers:
            if is_brake_panel:
                ons = brake_onsets(y)
                if ons.size:
                    ax.scatter(x_full[ons], np.full(ons.size, HARD_BRAKE_THRESH),
                               marker="^", s=35, color=color,
                               edgecolors="#cc0000", linewidths=0.7,
                               zorder=6, alpha=0.75)
            if is_speed_panel:
                ons = decel_onsets(y, _xt)
                if ons.size:
                    ax.scatter(x_full[ons], y[ons],
                               marker="v", s=35, color=color,
                               edgecolors="#cc0000", linewidths=0.7,
                               zorder=6, alpha=0.75)
            if is_steer_panel:
                l_ons, r_ons = steer_evade_onsets(y, _xt)
                if l_ons.size:
                    ax.scatter(x_full[l_ons], y[l_ons],
                               marker="<", s=35, color=color,
                               edgecolors="#7700cc", linewidths=0.7,
                               zorder=6, alpha=0.75)
                if r_ons.size:
                    ax.scatter(x_full[r_ons], y[r_ons],
                               marker=">", s=35, color=color,
                               edgecolors="#7700cc", linewidths=0.7,
                               zorder=6, alpha=0.75)
            if is_throttle_panel and throttle_off_indices is not None:
                ons_idx = (throttle_off_indices[ti]
                           if ti < len(throttle_off_indices)
                           else np.array([], dtype=int))
                if ons_idx.size:
                    ax.vlines(x_full[ons_idx], 0, 0.07,
                              color="#007733", linewidth=1.0,
                              zorder=6, alpha=0.55)

    # Bold mean
    if bold_y is not None:
        ax.plot(x_full, bold_y, color=color, lw=2.2, zorder=4, label=bold_label)

        # Markers on bold mean line
        if is_brake_panel:
            ons = brake_onsets(bold_y)
            if ons.size:
                ax.scatter(x_full[ons], np.full(ons.size, HARD_BRAKE_THRESH),
                           marker="^", s=50, color=color,
                           edgecolors="#cc0000", linewidths=0.9,
                           zorder=7, alpha=0.9)
        if is_speed_panel:
            ons = decel_onsets(bold_y, _xt)
            if ons.size:
                ax.scatter(x_full[ons], bold_y[ons],
                           marker="v", s=50, color=color,
                           edgecolors="#cc0000", linewidths=0.9,
                           zorder=7, alpha=0.9)
        if is_steer_panel:
            l_ons, r_ons = steer_evade_onsets(bold_y, _xt)
            if l_ons.size:
                ax.scatter(x_full[l_ons], bold_y[l_ons],
                           marker="<", s=50, color=color,
                           edgecolors="#7700cc", linewidths=0.9,
                           zorder=7, alpha=0.9)
            if r_ons.size:
                ax.scatter(x_full[r_ons], bold_y[r_ons],
                           marker=">", s=50, color=color,
                           edgecolors="#7700cc", linewidths=0.9,
                           zorder=7, alpha=0.9)

        # Legend phantoms
        if is_speed_panel:
            ax.scatter([], [], marker="v", s=35, color=color,
                       edgecolors="#cc0000", linewidths=0.8,
                       label=f"Hard decel onset (≥−{DECEL_G_THRESH} g / −2.9 m/s²)")
        if is_steer_panel:
            ax.scatter([], [], marker="<", s=35, color=color,
                       edgecolors="#7700cc", linewidths=0.8,
                       label=f"Evasive left (rate ≥{EVASIVE_STEER_THRESH:.0f} °/s)")
            ax.scatter([], [], marker=">", s=35, color=color,
                       edgecolors="#7700cc", linewidths=0.8,
                       label=f"Evasive right (rate ≥{EVASIVE_STEER_THRESH:.0f} °/s)")
        if is_throttle_panel and throttle_off_indices is not None:
            ax.plot([], [], color="#007733", linewidth=1.2,
                    label="Throttle-off onset  (pedal = 0)")

    # Axes
    ax.set_xlim(0, x_bounds[-1])
    if clamp_zero:
        ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=8)
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.grid(axis="y", which="major", alpha=0.35, lw=0.7, zorder=1)
    ax.grid(axis="y", which="minor", alpha=0.15, lw=0.4, zorder=1)

    if is_leftmost and ylabel:
        ax.set_ylabel(ylabel, fontsize=9)

    if is_bottom and mean_dur is not None:
        mid_ticks = [(x_bounds[ph] + x_bounds[ph + 1]) / 2
                     for ph in sorted(PHASES)]
        ax.set_xticks(mid_ticks)
        if dist_primary:
            lbl = [f"{PHASES[ph]}\n({phase_dist_m[ph]:.0f} m / ~{mean_dur[ph]:.0f} s)"
                   for ph in sorted(PHASES)]
        else:
            lbl = [f"{PHASES[ph]}\n({mean_dur[ph]:.0f} s / ~{phase_dist_m[ph]:.0f} m)"
                   for ph in sorted(PHASES)]
        ax.set_xticklabels(lbl, fontsize=7.5)
        ax.set_xticks([x_bounds[1], x_bounds[2]], minor=True)
    else:
        ax.set_xticks([])

    if is_leftmost and (bold_y is not None or traces_or_means):
        loc = "upper left" if is_brake_panel else "upper right"
        ax.legend(fontsize=7, loc=loc, framealpha=0.85)


# ── Per-TP figure ─────────────────────────────────────────────────────────────
def make_tp_figure(tp_name, cond_traces, x_full, x_bounds,
                   mean_dur, phase_dist_m, out_path,
                   x_full_time=None, dist_primary=False):
    n_rows = len(METRICS); n_cols = len(COND_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 5.2, n_rows * 2.9),
                              sharex=True, sharey="row")

    for col_i, cond in enumerate(COND_ORDER):
        traces = cond_traces.get(cond, [])
        color  = COND_COLORS[cond]
        n_tr   = len(traces)
        mean_y = tp_mean_trace(traces)

        toff_indices = [tr.get("throttle_off_onsets_idx", np.array([], dtype=int))
                        for tr in traces]

        for row_i, (metric, ylabel, clamp_zero) in enumerate(METRICS):
            ax = axes[row_i][col_i]
            ys = [tr[metric] for tr in traces]
            my = mean_y[metric] if mean_y else None

            draw_panel(
                ax, x_full, x_bounds, metric,
                traces_or_means=ys,
                color=color,
                bold_y=my,
                bold_label=f"Mean (N={n_tr})",
                show_individual_markers=True,
                is_leftmost=(col_i == 0),
                is_bottom=(row_i == n_rows - 1),
                ylabel=ylabel, clamp_zero=clamp_zero,
                mean_dur=mean_dur, phase_dist_m=phase_dist_m,
                n_rows=n_rows,
                x_full_time=x_full_time,
                dist_primary=dist_primary,
                throttle_off_indices=toff_indices,
            )
            if row_i == 0:
                ax.set_title(f"{cond}  ({n_tr} intersections)",
                             fontsize=10, fontweight="bold",
                             color=color, pad=6)

    xaxis_note = ("x-axis = mean phase distance (m)"
                  if dist_primary else "x-axis = mean phase duration (s)")
    fig.suptitle(
        f"{tp_name} — Speed / Brake / Throttle / Steering  across driving phases\n"
        f"Risky intersections only  ·  {xaxis_note}  "
        "·  thin = individual intersections  ·  bold = mean",
        fontsize=10, y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Group figure — all individual drives ─────────────────────────────────────
def make_group_figure_alltraces(all_cond_traces, x_full, x_bounds,
                                mean_dur, phase_dist_m, out_path,
                                x_full_time=None, xaxis_note="x-axis = mean phase duration (s)",
                                dist_primary=False, tp_labels=None):
    """
    all_cond_traces : {cond: [individual intersection traces across all TPs]}
    Thin lines = every single drive; bold = grand mean.

    x_full_time : time-based x array (seconds) for rate/decel detection.
                  Pass when x_full is distance-based (metres).  If None,
                  x_full is used for both plotting and detection.
    xaxis_note  : string shown in suptitle after "Risky intersections only  ·"
    tp_labels   : {cond: [tp_label_str, ...]} — one label per trace (same order
                  as all_cond_traces); if provided, each event marker gets a
                  small TP-number annotation.
    """
    _xt = x_full_time if x_full_time is not None else x_full
    n_rows = len(METRICS); n_cols = len(COND_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 5.2, n_rows * 2.9),
                              sharex=True, sharey="row")

    for col_i, cond in enumerate(COND_ORDER):
        color  = COND_COLORS[cond]
        traces = all_cond_traces.get(cond, [])
        n_tr   = len(traces)

        grand_mean = tp_mean_trace(traces)  # mean over all individual traces

        for row_i, (metric, ylabel, clamp_zero) in enumerate(METRICS):
            ax = axes[row_i][col_i]
            ys = [tr[metric] for tr in traces]
            gm = grand_mean[metric] if grand_mean else None

            # Use lower alpha since there are many more traces
            is_brake_panel    = (metric == "brake")
            is_speed_panel    = (metric == "speed_kmh")
            is_steer_panel    = (metric == "steering")
            is_throttle_panel = (metric == "throttle")

            for ph_id in sorted(PHASES):
                ax.axvspan(x_bounds[ph_id], x_bounds[ph_id + 1],
                           color=PHASE_COLORS[ph_id], alpha=1.0, zorder=0)
            ax.axvline(x_bounds[1], color="#888888", lw=0.8, ls="--", zorder=2)
            ax.axvline(x_bounds[2], color="#888888", lw=0.8, ls="--", zorder=2)
            if not clamp_zero:
                ax.axhline(0, color="#888888", lw=0.7, ls=":", zorder=2)
            if is_brake_panel:
                ax.axhline(HARD_BRAKE_THRESH, color="#cc0000", lw=0.9, ls="--",
                           zorder=2,
                           label=f"Hard brake (≥{HARD_BRAKE_THRESH} pedal, ≈−0.3 g / −2.9 m/s²)")

            lbl_list = (tp_labels.get(cond, []) if tp_labels is not None else [])

            def _annotate_markers(ax, x_positions, y_positions, trace_lbl):
                """Add a small TP-number label above each event marker."""
                if not trace_lbl:
                    return
                for xp, yp in zip(x_positions, y_positions):
                    ax.annotate(
                        trace_lbl,
                        xy=(xp, yp),
                        xytext=(0, 4),
                        textcoords="offset points",
                        fontsize=4.5, ha="center", va="bottom",
                        color=color, alpha=0.9, fontweight="bold",
                        zorder=8,
                    )

            for ti, (tr, y) in enumerate(zip(traces, ys)):
                trace_lbl = lbl_list[ti] if ti < len(lbl_list) else ""
                ax.plot(x_full, y, color=color, lw=0.5, alpha=0.12, zorder=3)
                if is_brake_panel:
                    ons = brake_onsets(y)
                    if ons.size:
                        ax.scatter(x_full[ons],
                                   np.full(ons.size, HARD_BRAKE_THRESH),
                                   marker="^", s=18, color=color,
                                   edgecolors="#cc0000", linewidths=0.5,
                                   zorder=5, alpha=0.45)
                        _annotate_markers(ax, x_full[ons],
                                          np.full(ons.size, HARD_BRAKE_THRESH),
                                          trace_lbl)
                if is_speed_panel:
                    ons = decel_onsets(y, _xt)
                    if ons.size:
                        ax.scatter(x_full[ons], y[ons],
                                   marker="v", s=18, color=color,
                                   edgecolors="#cc0000", linewidths=0.5,
                                   zorder=5, alpha=0.45)
                        _annotate_markers(ax, x_full[ons], y[ons], trace_lbl)
                if is_steer_panel:
                    l_ons, r_ons = steer_evade_onsets(y, _xt)
                    if l_ons.size:
                        ax.scatter(x_full[l_ons], y[l_ons],
                                   marker="<", s=18, color=color,
                                   edgecolors="#7700cc", linewidths=0.5,
                                   zorder=5, alpha=0.45)
                        _annotate_markers(ax, x_full[l_ons], y[l_ons], trace_lbl)
                    if r_ons.size:
                        ax.scatter(x_full[r_ons], y[r_ons],
                                   marker=">", s=18, color=color,
                                   edgecolors="#7700cc", linewidths=0.5,
                                   zorder=5, alpha=0.45)
                        _annotate_markers(ax, x_full[r_ons], y[r_ons], trace_lbl)
                if is_throttle_panel:
                    # use pre-computed onsets (pedal = 0, ≥THROTTLE_OFF_MIN_MS raw ms)
                    ons_idx = tr.get("throttle_off_onsets_idx",
                                     np.array([], dtype=int))
                    if ons_idx.size:
                        ax.vlines(x_full[ons_idx], 0, 0.07,
                                  color="#007733", linewidth=0.8,
                                  zorder=5, alpha=0.35)

            # Legend entry for throttle-off rug ticks
            if is_throttle_panel:
                ax.plot([], [], color="#007733", linewidth=1.2,
                        label="Throttle-off onset  (pedal = 0)")

            if gm is not None:
                ax.plot(x_full, gm, color=color, lw=2.2, zorder=4,
                        label="_nolegend_")
                # Markers on grand mean only
                if is_brake_panel:
                    ons = brake_onsets(gm)
                    if ons.size:
                        ax.scatter(x_full[ons],
                                   np.full(ons.size, HARD_BRAKE_THRESH),
                                   marker="^", s=50, color=color,
                                   edgecolors="#cc0000", linewidths=0.9,
                                   zorder=7, alpha=0.9)
                if is_speed_panel:
                    ons = decel_onsets(gm, _xt)
                    if ons.size:
                        ax.scatter(x_full[ons], gm[ons],
                                   marker="v", s=50, color=color,
                                   edgecolors="#cc0000", linewidths=0.9,
                                   zorder=7, alpha=0.9)
                    ax.scatter([], [], marker="v", s=35, color=color,
                               edgecolors="#cc0000", linewidths=0.8,
                               label=f"Hard decel onset (≥−{DECEL_G_THRESH} g / −2.9 m/s²)")
                if is_steer_panel:
                    l_ons, r_ons = steer_evade_onsets(gm, _xt)
                    if l_ons.size:
                        ax.scatter(x_full[l_ons], gm[l_ons],
                                   marker="<", s=50, color=color,
                                   edgecolors="#7700cc", linewidths=0.9,
                                   zorder=7, alpha=0.9)
                    if r_ons.size:
                        ax.scatter(x_full[r_ons], gm[r_ons],
                                   marker=">", s=50, color=color,
                                   edgecolors="#7700cc", linewidths=0.9,
                                   zorder=7, alpha=0.9)
                    ax.scatter([], [], marker="<", s=35, color=color,
                               edgecolors="#7700cc", linewidths=0.8,
                               label=f"Evasive left (rate ≥{EVASIVE_STEER_THRESH:.0f} °/s)")
                    ax.scatter([], [], marker=">", s=35, color=color,
                               edgecolors="#7700cc", linewidths=0.8,
                               label=f"Evasive right (rate ≥{EVASIVE_STEER_THRESH:.0f} °/s)")

            ax.set_xlim(0, x_bounds[-1])
            if clamp_zero:
                ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=8)
            ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
            ax.grid(axis="y", which="major", alpha=0.35, lw=0.7, zorder=1)
            ax.grid(axis="y", which="minor", alpha=0.15, lw=0.4, zorder=1)

            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=9)

            if row_i == n_rows - 1:
                mid_ticks = [(x_bounds[ph] + x_bounds[ph + 1]) / 2
                             for ph in sorted(PHASES)]
                ax.set_xticks(mid_ticks)
                if dist_primary:
                    lbl = [f"{PHASES[ph]}\n({phase_dist_m[ph]:.0f} m / ~{mean_dur[ph]:.0f} s)"
                           for ph in sorted(PHASES)]
                else:
                    lbl = [f"{PHASES[ph]}\n({mean_dur[ph]:.0f} s / ~{phase_dist_m[ph]:.0f} m)"
                           for ph in sorted(PHASES)]
                ax.set_xticklabels(lbl, fontsize=7.5)
                ax.set_xticks([x_bounds[1], x_bounds[2]], minor=True)
            else:
                ax.set_xticks([])

            if row_i == 0:
                ax.set_title(f"{cond}  ({n_tr} drives)",
                             fontsize=10, fontweight="bold",
                             color=color, pad=6)

            if col_i == 0 and gm is not None:
                loc = "upper left" if is_brake_panel else "upper right"
                ax.legend(fontsize=7, loc=loc, framealpha=0.85)

    fig.suptitle(
        "GROUP — Speed / Brake / Throttle / Steering  across driving phases\n"
        f"Risky intersections only  ·  {xaxis_note}  "
        "·  thin = all individual drives  ·  bold = grand mean",
        fontsize=10, y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    # ── Pass 1: collect all traces and pool phase durations ───────────────────
    print("Pass 1: collecting traces from all TPs...")
    global_phase_durs   = {ph_id: [] for ph_id in PHASES}
    global_phase_dists  = {ph_id: [] for ph_id in PHASES}
    all_tp_cond_traces  = {}   # {tp_name: {cond: [traces_dist]}}

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)
        cond_traces    = {}

        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"),
                                              key=lambda p: _nat_key(p.name))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_traces:
                continue
            risk_flags  = (risky_sessions[sess_idx]
                           if sess_idx < len(risky_sessions) else [])
            skip_segs   = BAD_SEGMENTS.get((tp_num, cond), set())
            traces_d, phase_durs, phase_dists = build_traces(
                str(fp), risk_flags, skip_seg_indices=skip_segs)
            if traces_d:
                cond_traces[cond] = traces_d
                for ph_id in PHASES:
                    global_phase_durs[ph_id].extend(phase_durs[ph_id])
                    global_phase_dists[ph_id].extend(phase_dists[ph_id])

        if cond_traces:
            all_tp_cond_traces[tp_dir.name] = cond_traces
            n_traces = {c: len(t) for c, t in cond_traces.items()}
            print(f"  {tp_dir.name}: {n_traces}")

    # ── Global x-axis — time (seconds) ────────────────────────────────────────
    mean_dur = {ph_id: float(np.mean(global_phase_durs[ph_id]))
                for ph_id in PHASES}
    x_bounds = [0.0]
    for ph_id in sorted(PHASES):
        x_bounds.append(x_bounds[-1] + mean_dur[ph_id])
    total_dur = x_bounds[-1]

    x_phase = {ph_id: np.linspace(x_bounds[ph_id], x_bounds[ph_id + 1], N_RESAMPLE)
               for ph_id in sorted(PHASES)}
    x_full  = np.concatenate([x_phase[ph_id] for ph_id in sorted(PHASES)])

    # ── Global x-axis — distance (metres) ─────────────────────────────────────
    mean_dist = {ph_id: float(np.mean(global_phase_dists[ph_id]))
                 for ph_id in PHASES}
    x_bounds_m = [0.0]
    for ph_id in sorted(PHASES):
        x_bounds_m.append(x_bounds_m[-1] + mean_dist[ph_id])

    x_phase_m = {ph_id: np.linspace(x_bounds_m[ph_id], x_bounds_m[ph_id + 1], N_RESAMPLE)
                 for ph_id in sorted(PHASES)}
    x_full_m  = np.concatenate([x_phase_m[ph_id] for ph_id in sorted(PHASES)])

    print(f"\nGlobal mean phase durations:")
    for ph_id, label in PHASES.items():
        print(f"  {label:15s}: {mean_dur[ph_id]:.1f} s / ~{mean_dist[ph_id]:.0f} m")
    print(f"  Total            : {total_dur:.1f} s")

    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Per-TP figures ─────────────────────────────────────────────────────────
    print(f"\nGenerating per-TP figures ({len(all_tp_cond_traces)} TPs)...")
    for tp_name, cond_traces in all_tp_cond_traces.items():
        out_path = os.path.join(OUT_DIR, f"{tp_name}_speed_brake_profile_dist.png")
        make_tp_figure(tp_name, cond_traces, x_full_m, x_bounds_m,
                       mean_dur, mean_dist, out_path,
                       x_full_time=x_full, dist_primary=True)

    # ── Group figure (all individual drives, distance-based x-axis) ───────────
    print("\nGenerating group figure (all individual drives)...")
    all_cond_traces_dist  = {cond: [] for cond in COND_ORDER}
    all_cond_tp_labels    = {cond: [] for cond in COND_ORDER}
    for tp_name, cond_traces in all_tp_cond_traces.items():
        if tp_name in GROUP_EXCLUDE:
            continue
        tp_short = tp_name.replace("TP", "")   # "16" instead of "TP16"
        for cond, traces in cond_traces.items():
            all_cond_traces_dist[cond].extend(traces)
            all_cond_tp_labels[cond].extend([tp_short] * len(traces))
    for cond, traces in all_cond_traces_dist.items():
        print(f"  {cond}: {len(traces)} individual drives")

    dist_out = os.path.join(OUT_DIR, "GROUP_speed_brake_profile_alldrives_dist.png")
    make_group_figure_alltraces(
        all_cond_traces_dist, x_full_m, x_bounds_m,
        mean_dur, mean_dist, dist_out,
        x_full_time=x_full,
        xaxis_note="x-axis = mean phase distance (m)  ·  phase labels show approx. time",
        dist_primary=True,
        tp_labels=all_cond_tp_labels,
    )

    # ── Group figure (distance-based, complete TPs only) ──────────────────────
    print("\nGenerating group figure (distance-based, complete TPs only)...")
    complete_tp_names = [tp for tp, cd in all_tp_cond_traces.items()
                         if all(c in cd for c in COND_ORDER)
                         and tp not in GROUP_EXCLUDE]
    print(f"  TPs with all conditions: {complete_tp_names}")
    excluded = [tp for tp in all_tp_cond_traces if tp not in complete_tp_names]
    if excluded:
        print(f"  Excluded (incomplete):   {excluded}")

    all_cond_traces_dist_complete = {cond: [] for cond in COND_ORDER}
    all_cond_tp_labels_complete   = {cond: [] for cond in COND_ORDER}
    for tp in complete_tp_names:
        tp_short = tp.replace("TP", "")
        for cond, traces in all_tp_cond_traces[tp].items():
            all_cond_traces_dist_complete[cond].extend(traces)
            all_cond_tp_labels_complete[cond].extend([tp_short] * len(traces))
    for cond, traces in all_cond_traces_dist_complete.items():
        print(f"  {cond}: {len(traces)} individual drives")

    complete_out = os.path.join(OUT_DIR,
                                "GROUP_speed_brake_profile_alldrives_dist_complete.png")
    make_group_figure_alltraces(
        all_cond_traces_dist_complete, x_full_m, x_bounds_m,
        mean_dur, mean_dist, complete_out,
        x_full_time=x_full,
        xaxis_note=(f"x-axis = mean phase distance (m)  ·  phase labels show approx. time"
                    f"  ·  complete TPs only (N={len(complete_tp_names)})"),
        dist_primary=True,
        tp_labels=all_cond_tp_labels_complete,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
