"""
plot_event_counts_boxplot.py

Box-plot version of GROUP_event_counts_barchart.
Layout:  2 rows (Risky / Non-risky)  ×  4 columns (event types)
Each panel:
  - Box  = IQR  (Q1–Q3), filled with condition colour
  - Whiskers = 1.5 × IQR  (or min/max if no outliers)
  - Individual TP dots overlaid as a jittered strip (all N=13)
  - Outlier dots  enlarged + labelled with TP number
  - Significance brackets (Wilcoxon, Holm k=3)
  - Shared y-scale between Risky and Non-risky rows per column

Output:
    TP data/Simplified/Speed_Brake_Profiles/GROUP_event_counts_boxplot.png
"""

import csv, os, re
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# ── Settings ──────────────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
OUT_DIR   = os.path.join(SIMP_DIR, "Speed_Brake_Profiles")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

N_RESAMPLE        = 100
N_INTERSECTIONS   = 10
MIN_GAP           = 10
HARD_BRAKE_THRESH    = 0.5
DECEL_G_THRESH       = 0.3
EVASIVE_STEER_THRESH = 40.0
THROTTLE_OFF_THRESH  = 0.0
THROTTLE_OFF_MIN_MS  = 0

GROUP_EXCLUDE = {"TP5", "TP8"}
BAD_SEGMENTS  = {
    (16, "Concept B"): {0},
    (18, "Concept B"): {0},
}

PHASE_COL  = "Driving_Phase"
PHASES     = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
COND_ORDER = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#555555",
    "Concept B": "#4878CF",
    "Concept A": "#e06800",
}

EVENT_TYPES = ["Hard decel", "Hard brake", "Throttle-off", "Evasive steer"]
EVENT_LABELS = {
    "Hard decel":    f"Hard decel\n(>=-{DECEL_G_THRESH} g)",
    "Hard brake":    f"Hard brake\n(>={HARD_BRAKE_THRESH} pedal)",
    "Throttle-off":  f"Throttle-off\n(pedal=0, any duration)",
    "Evasive steer": f"Evasive steer\n(rate >={EVASIVE_STEER_THRESH:.0f} deg/s, L+R)",
}

# ── Data-loading helpers ───────────────────────────────────────────────────────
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

def build_traces(filepath, risk_flags, n_resample=N_RESAMPLE,
                 skip_seg_indices=None, risk_value=1):
    ts, speed, brake, throttle, steering, phase = load_session(filepath)
    segs = trim_segments(find_segments(phase))
    metric_arrays = {"speed_kmh": speed, "brake": brake,
                     "throttle": throttle, "steering": steering}
    traces = []
    phase_durs  = {ph_id: [] for ph_id in PHASES}
    phase_dists = {ph_id: [] for ph_id in PHASES}
    for seg_idx, (s, e) in enumerate(segs):
        if skip_seg_indices and seg_idx in skip_seg_indices: continue
        if seg_idx >= len(risk_flags): continue
        if risk_flags[seg_idx] != risk_value: continue
        phase_data = {}; phase_dur = {}; phase_dist = {}
        for ph_id in PHASES:
            idx = np.array([i for i in range(s, e+1) if phase[i] == str(ph_id)])
            if len(idx) < 2:
                phase_data[ph_id] = None
            else:
                t_ph  = ts[idx]; dur_s = (t_ph[-1] - t_ph[0]) / 1000.0
                phase_dur[ph_id] = dur_s
                x_norm = np.linspace(0, 1, n_resample)
                spd_ms = speed[idx] / 3.6; dt_s = np.diff(t_ph / 1000.0)
                cum_d  = np.concatenate([[0.0], np.cumsum(spd_ms[:-1] * dt_s)])
                total_d = float(cum_d[-1]); phase_dist[ph_id] = total_d
                t_rel = (t_ph - t_ph[0]) / (t_ph[-1] - t_ph[0] + 1e-9)
                d_rel = (cum_d / total_d) if total_d > 1.0 else t_rel
                phase_data[ph_id] = {k: np.interp(x_norm, d_rel, arr[idx])
                                      for k, arr in metric_arrays.items()}
        if any(v is None for v in phase_data.values()): continue
        trace = {k: np.concatenate([phase_data[ph_id][k] for ph_id in sorted(PHASES)])
                 for k in metric_arrays}
        thr_seg = throttle[np.arange(s, e + 1)]
        below   = (thr_seg <= THROTTLE_OFF_THRESH).astype(int)
        trace["throttle_off_count"] = int((np.diff(below) == 1).sum())
        traces.append(trace)
        for ph_id in PHASES:
            phase_durs[ph_id].append(phase_dur[ph_id])
            phase_dists[ph_id].append(phase_dist[ph_id])
    return traces, phase_durs, phase_dists

# ── Event detection ────────────────────────────────────────────────────────────
def brake_onsets(y):
    above = (y >= HARD_BRAKE_THRESH).astype(int)
    return np.where(np.diff(above) == 1)[0] + 1

def decel_onsets(y_speed, x_full):
    win = 5; half = win // 2
    spd_ms = y_speed / 3.6
    sm = np.convolve(spd_ms, np.ones(win)/win, mode="same")
    sm[:half] = spd_ms[:half]; sm[-half:] = spd_ms[-half:]
    dt = np.diff(x_full); dt_s = np.where(dt > 0, dt, np.inf)
    dg = (np.diff(sm) / dt_s) / 9.81
    for bi in [N_RESAMPLE-1, 2*N_RESAMPLE-1]:
        if bi < len(dg): dg[bi] = 0.0
    dg[:half] = 0.0; dg[-half:] = 0.0
    return np.where(np.diff((dg < -DECEL_G_THRESH).astype(int)) == 1)[0] + 1

def steer_evade_onsets(y_steer, x_full):
    win = 5; half = win // 2
    sm = np.convolve(y_steer, np.ones(win)/win, mode="same")
    sm[:half] = y_steer[:half]; sm[-half:] = y_steer[-half:]
    dt = np.diff(x_full); dt_s = np.where(dt > 0, dt, np.inf)
    rate = np.diff(sm) / dt_s
    for bi in [N_RESAMPLE-1, 2*N_RESAMPLE-1]:
        if bi < len(rate): rate[bi] = 0.0
    rate[:half] = 0.0; rate[-half:] = 0.0
    l_ons = np.where(np.diff((rate >  EVASIVE_STEER_THRESH).astype(int)) == 1)[0] + 1
    r_ons = np.where(np.diff((rate < -EVASIVE_STEER_THRESH).astype(int)) == 1)[0] + 1
    return l_ons, r_ons

# ── Statistics helpers ─────────────────────────────────────────────────────────
def wilcoxon_safe(a, b):
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    if np.all(diff == 0):
        return 1.0
    try:
        _, p = stats.wilcoxon(a, b, zero_method="zsplit", alternative="two-sided")
        return float(p)
    except ValueError:
        return 1.0

def wilcoxon_full(a, b):
    diff      = np.array(a, dtype=float) - np.array(b, dtype=float)
    n_nonzero = int(np.sum(diff != 0))
    if n_nonzero == 0:
        return 1.0, 0.0
    try:
        res  = stats.wilcoxon(a, b, zero_method="zsplit", alternative="two-sided")
        T    = float(res.statistic)
        p    = float(res.pvalue)
        maxT = n_nonzero * (n_nonzero + 1) / 2.0
        r    = abs(1.0 - 2.0 * T / maxT) if maxT > 0 else 0.0
        return p, min(r, 1.0)
    except ValueError:
        return 1.0, 0.0

def holm_correct(raw_pvals):
    k     = len(raw_pvals)
    order = np.argsort(raw_pvals)
    adj   = [min(raw_pvals[order[i]] * (k - i), 1.0) for i in range(k)]
    for i in range(1, k):
        if adj[i] < adj[i - 1]:
            adj[i] = adj[i - 1]
    result = [0.0] * k
    for rank, orig_i in enumerate(order):
        result[orig_i] = adj[rank]
    return result

def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def draw_bracket(ax, x1, x2, y_base, tick_h, label, significant):
    color = "#222222" if significant else "#aaaaaa"
    lw    = 1.2        if significant else 0.8
    fs    = 7.5        if significant else 6.5
    ax.plot([x1, x1, x2, x2],
            [y_base, y_base + tick_h, y_base + tick_h, y_base],
            lw=lw, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y_base + tick_h * 1.15, label,
            ha="center", va="bottom", fontsize=fs,
            color=color, clip_on=False)

# ── Count arrays ───────────────────────────────────────────────────────────────
def build_count_arrays(all_tp_cond_traces, complete_tp_names, x_full):
    data = {ev: {c: np.zeros(len(complete_tp_names), dtype=int)
                 for c in COND_ORDER}
            for ev in EVENT_TYPES}
    for ti, tp_name in enumerate(complete_tp_names):
        for cond in COND_ORDER:
            for tr in all_tp_cond_traces[tp_name].get(cond, []):
                data["Hard decel"][cond][ti]    += decel_onsets(tr["speed_kmh"], x_full).size
                data["Hard brake"][cond][ti]    += brake_onsets(tr["brake"]).size
                data["Throttle-off"][cond][ti]  += tr.get("throttle_off_count", 0)
                l_ons, r_ons = steer_evade_onsets(tr["steering"], x_full)
                data["Evasive steer"][cond][ti] += l_ons.size + r_ons.size
    return data

# ── Box-plot row ───────────────────────────────────────────────────────────────
def plot_row_box(axes_row, data, complete_tp_names,
                 n_drives, row_label, rng, shared_maxes=None):
    """
    Fill one row of axes (4 panels) with box plots.
    - Coloured box (IQR) per condition
    - Whiskers = 1.5 × IQR
    - All individual TP dots overlaid as a jittered strip (small, low alpha)
    - Outlier dots drawn larger and labelled with TP number
    - Significance brackets (Wilcoxon, Holm k=3)
    """
    N_TPS   = len(complete_tp_names)
    x_conds = np.arange(len(COND_ORDER), dtype=float)
    box_w   = 0.52
    pairs   = [(0, 1), (1, 2), (0, 2)]

    for ax, ev in zip(axes_row, EVENT_TYPES):
        vals = [data[ev][c].astype(float) for c in COND_ORDER]

        # ── Box plot (patch_artist so we can colour the boxes) ──────────────
        bp = ax.boxplot(
            vals,
            positions=x_conds,
            widths=box_w,
            patch_artist=True,
            showfliers=False,          # we draw outliers manually below
            medianprops=dict(color="black",   linewidth=2.2, solid_capstyle="round"),
            boxprops=dict(linewidth=1.2,      linestyle="-"),
            whiskerprops=dict(linewidth=1.0,  linestyle="--", color="#444444"),
            capprops=dict(linewidth=1.4,      color="#444444"),
            zorder=3,
        )

        for patch, cond in zip(bp["boxes"], COND_ORDER):
            patch.set_facecolor(COND_COLORS[cond])
            patch.set_alpha(0.72)
            patch.set_edgecolor("#333333")

        # ── Jittered strip for ALL TP dots ──────────────────────────────────
        for ci, cond in enumerate(COND_ORDER):
            v      = vals[ci]
            jitter = rng.uniform(-box_w * 0.30, box_w * 0.30, size=N_TPS)
            ax.scatter(x_conds[ci] + jitter, v,
                       s=20, color=COND_COLORS[cond],
                       edgecolors="white", linewidths=0.4,
                       alpha=0.40, zorder=5)

        # ── Outlier dots (larger) + TP labels ───────────────────────────────
        for ci, cond in enumerate(COND_ORDER):
            v = vals[ci]
            if len(v) < 2:
                continue
            q1, q3 = np.percentile(v, [25, 75])
            iqr    = q3 - q1
            lo     = q1 - 1.5 * iqr
            hi     = q3 + 1.5 * iqr
            for j, yj in enumerate(v):
                if yj < lo or yj > hi:
                    tp_short = complete_tp_names[j].replace("TP", "")
                    ax.scatter([x_conds[ci]], [yj],
                               s=42, color=COND_COLORS[cond],
                               edgecolors="#222222", linewidths=0.7,
                               zorder=7)
                    ax.text(x_conds[ci] + 0.08, yj, tp_short,
                            ha="left", va="center",
                            fontsize=5.5, fontweight="bold",
                            color=COND_COLORS[cond], zorder=8)

        # ── Significance brackets ────────────────────────────────────────────
        raw_ps  = [wilcoxon_safe(vals[i], vals[j]) for (i, j) in pairs]
        adj_ps  = holm_correct(raw_ps)
        pvals   = {pair: adj_ps[idx] for idx, pair in enumerate(pairs)}

        data_max = (shared_maxes[ev] if shared_maxes is not None
                    else max(int(v.max()) for v in vals))
        y_step   = max(data_max * 0.18, 0.5)
        tick_h   = y_step * 0.35
        bracket_y = {
            (0, 1): data_max + y_step * 1.0,
            (1, 2): data_max + y_step * 1.0,
            (0, 2): data_max + y_step * 2.2,
        }
        for (i, j) in pairs:
            p = pvals[(i, j)]
            draw_bracket(ax, x_conds[i], x_conds[j],
                         bracket_y[(i, j)], tick_h,
                         sig_stars(p), significant=(p < 0.05))

        # ── Axes cosmetics ───────────────────────────────────────────────────
        top_y = bracket_y[(0, 2)] + tick_h * 3.5
        ax.set_ylim(-0.4, top_y)
        ax.set_xlim(-0.65, 2.65)
        ax.set_xticks(x_conds)
        ax.set_xticklabels([f"{c}\n(N={n_drives[c]})" for c in COND_ORDER],
                           fontsize=7.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.3, lw=0.7, zorder=0)
        ax.tick_params(labelsize=8)
        ax.axhline(0, color="#aaaaaa", lw=0.6, zorder=1)

    axes_row[0].set_ylabel(
        f"{row_label}\n\nEvent count per TP\n(total across intersections)",
        fontsize=8, labelpad=6)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    # Pass 1: collect risky + non-risky traces for every TP/condition
    global_phase_durs   = {ph_id: [] for ph_id in PHASES}
    global_phase_dists  = {ph_id: [] for ph_id in PHASES}
    all_risky    = {}
    all_nonrisky = {}

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)
        risky_cond     = {}
        nonrisky_cond  = {}

        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"),
                                              key=lambda p: _nat_key(p.name))):
            cond = detect_condition(fp.name)
            if cond is None or cond in risky_cond: continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            skip_segs  = BAD_SEGMENTS.get((tp_num, cond), set())

            tr_r, pd, pdist = build_traces(str(fp), risk_flags,
                                           skip_seg_indices=skip_segs,
                                           risk_value=1)
            tr_nr, _, _ = build_traces(str(fp), risk_flags, risk_value=0)

            if tr_r:
                risky_cond[cond] = tr_r
                for ph_id in PHASES:
                    global_phase_durs[ph_id].extend(pd[ph_id])
                    global_phase_dists[ph_id].extend(pdist[ph_id])
            if tr_nr:
                nonrisky_cond[cond] = tr_nr

        if risky_cond:
            all_risky[tp_dir.name]    = risky_cond
        if nonrisky_cond:
            all_nonrisky[tp_dir.name] = nonrisky_cond

    # Time-based x_full
    mean_dur = {ph_id: float(np.mean(global_phase_durs[ph_id])) for ph_id in PHASES}
    x_bounds = [0.0]
    for ph_id in sorted(PHASES): x_bounds.append(x_bounds[-1] + mean_dur[ph_id])
    x_full = np.concatenate([np.linspace(x_bounds[ph_id], x_bounds[ph_id+1], N_RESAMPLE)
                              for ph_id in sorted(PHASES)])

    # Complete TPs only (must have all 3 conditions in RISKY data)
    complete_tp_names = sorted(
        [tp for tp, cd in all_risky.items()
         if all(c in cd for c in COND_ORDER) and tp not in GROUP_EXCLUDE],
        key=_nat_key
    )
    print(f"Complete TPs (N={len(complete_tp_names)}): {complete_tp_names}")

    # Drive counts
    n_drives_risky = {c: sum(len(all_risky[tp].get(c, []))
                             for tp in complete_tp_names)
                      for c in COND_ORDER}
    n_drives_nonrisky = {c: sum(len(all_nonrisky.get(tp, {}).get(c, []))
                                for tp in complete_tp_names)
                         for c in COND_ORDER}

    # Count arrays
    data_risky    = build_count_arrays(all_risky,    complete_tp_names, x_full)
    data_nonrisky = build_count_arrays(all_nonrisky, complete_tp_names, x_full)

    # Shared y-axis maximum per event type (max across both rows)
    shared_maxes = {
        ev: max(
            max(int(data_risky[ev][c].max())    for c in COND_ORDER),
            max(int(data_nonrisky[ev][c].max()) for c in COND_ORDER),
        )
        for ev in EVENT_TYPES
    }

    # ── Figure ────────────────────────────────────────────────────────────────
    N_TPS = len(complete_tp_names)
    rng   = np.random.default_rng(42)

    fig, axes = plt.subplots(2, 4, figsize=(16, 10),
                             gridspec_kw={"hspace": 0.52, "wspace": 0.32})

    # Column titles (top row only)
    for ax, ev in zip(axes[0], EVENT_TYPES):
        ax.set_title(EVENT_LABELS[ev], fontsize=9, fontweight="bold", pad=6)

    plot_row_box(axes[0], data_risky,    complete_tp_names,
                 n_drives_risky,    "RISKY intersections",     rng, shared_maxes)
    plot_row_box(axes[1], data_nonrisky, complete_tp_names,
                 n_drives_nonrisky, "NON-RISKY intersections", rng, shared_maxes)

    # Row background shading
    for ax in axes[0]:
        ax.set_facecolor("#fff5f5")
    for ax in axes[1]:
        ax.set_facecolor("#f5f8ff")

    fig.suptitle(
        f"Event counts — complete TPs only  (N={N_TPS})  |  TP5, TP8, TP14 excluded\n"
        "Box = IQR  ·  whiskers = 1.5 × IQR  ·  line = median  ·  "
        "dots = individual TPs  ·  labelled dots = outliers  ·  "
        "brackets = Wilcoxon, Holm-corrected  (* p<.05  ** p<.01  *** p<.001  ns)",
        fontsize=9.5, y=1.01
    )

    out_path = os.path.join(OUT_DIR, "GROUP_event_counts_boxplot.png")
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
