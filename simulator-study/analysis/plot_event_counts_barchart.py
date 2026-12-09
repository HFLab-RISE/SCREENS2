"""
plot_event_counts_barchart.py

Grouped bar chart (mean per TP + individual TP dots) for each event type,
with pairwise Wilcoxon signed-rank brackets (Bonferroni-corrected ×3 per panel).

Output:
    TP data/Simplified/Speed_Brake_Profiles/GROUP_event_counts_barchart.png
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

# ── Settings (mirror plot_speed_brake_allTP.py exactly) ──────────────────────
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
THROTTLE_OFF_THRESH  = 0.0    # pedal must be exactly 0
THROTTLE_OFF_MIN_MS  = 0      # no minimum duration — count every onset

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

# ── Data-loading helpers (identical to main script) ───────────────────────────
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
    """risk_value=1 → risky segments only; risk_value=0 → non-risky only."""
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
                bin_edges = np.linspace(0, 1, n_resample + 1)
                x_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                bin_idx   = np.clip(np.digitize(d_rel, bin_edges) - 1, 0, n_resample - 1)
                resampled = {}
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
                phase_data[ph_id] = resampled
        if any(v is None for v in phase_data.values()): continue
        trace = {k: np.concatenate([phase_data[ph_id][k] for ph_id in sorted(PHASES)])
                 for k in metric_arrays}
        # Raw-time throttle-off count for this segment (every onset, no min duration)
        thr_seg = throttle[np.arange(s, e + 1)]
        below   = (thr_seg <= THROTTLE_OFF_THRESH).astype(int)
        trace["throttle_off_count"] = int((np.diff(below) == 1).sum())
        traces.append(trace)
        for ph_id in PHASES:
            phase_durs[ph_id].append(phase_dur[ph_id])
            phase_dists[ph_id].append(phase_dist[ph_id])
    return traces, phase_durs, phase_dists

# ── Event detection (identical to main script) ────────────────────────────────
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

# ── Statistics helpers ────────────────────────────────────────────────────────
def wilcoxon_safe(a, b):
    """Paired Wilcoxon signed-rank test; returns p-value (two-sided)."""
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    if np.all(diff == 0):
        return 1.0
    try:
        _, p = stats.wilcoxon(a, b, zero_method="zsplit", alternative="two-sided")
        return float(p)
    except ValueError:
        return 1.0

def wilcoxon_full(a, b):
    """
    Paired Wilcoxon signed-rank test.
    Returns (raw_p, rank_biserial_r).
    rank-biserial r = |1 − 2T / (n(n+1)/2)| where T = smaller rank sum,
    n = number of non-zero differences.  Ranges 0–1 (0 = no effect, 1 = max).
    """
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
    """
    Holm-Bonferroni step-down correction.
    raw_pvals : list of raw p-values (any order).
    Returns   : list of corrected p-values in the same order.
    """
    k     = len(raw_pvals)
    order = np.argsort(raw_pvals)           # sort indices small → large
    adj   = [min(raw_pvals[order[i]] * (k - i), 1.0) for i in range(k)]
    # Enforce monotonicity: adjusted p-values must be non-decreasing
    for i in range(1, k):
        if adj[i] < adj[i - 1]:
            adj[i] = adj[i - 1]
    # Map back to original order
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
    """Draw a significance bracket between x1 and x2."""
    color = "#222222" if significant else "#aaaaaa"
    lw    = 1.2        if significant else 0.8
    fs    = 7.5        if significant else 6.5
    ax.plot([x1, x1, x2, x2],
            [y_base, y_base + tick_h, y_base + tick_h, y_base],
            lw=lw, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y_base + tick_h * 1.15, label,
            ha="center", va="bottom", fontsize=fs,
            color=color, clip_on=False)

# ── Main ──────────────────────────────────────────────────────────────────────
def build_count_arrays(all_tp_cond_traces, complete_tp_names, x_full):
    """Return per-TP count arrays for each event type and condition."""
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


def plot_row(axes_row, data, complete_tp_names, all_tp_cond_traces,
             n_drives, row_label, rng, shared_maxes=None):
    """Fill one row of axes (4 panels) with bars, dots, and brackets.

    shared_maxes : {ev: int} — if provided, use these as data_max for each
                  event type so both rows share the same y-scale per column.
    """
    N_TPS   = len(complete_tp_names)
    bar_w   = 0.55
    x_conds = np.arange(len(COND_ORDER))
    pairs   = [(0, 1), (1, 2), (0, 2)]

    for ax, ev in zip(axes_row, EVENT_TYPES):
        vals  = [data[ev][c] for c in COND_ORDER]
        means = [v.mean() for v in vals]
        cis   = [stats.t.ppf(0.975, df=N_TPS-1) * v.std(ddof=1) / np.sqrt(N_TPS)
                 for v in vals]

        # Bars + CI + mean label
        for ci, cond in enumerate(COND_ORDER):
            ax.bar(x_conds[ci], means[ci], width=bar_w,
                   color=COND_COLORS[cond], edgecolor="white",
                   linewidth=0.6, alpha=0.82, zorder=3)
            ax.errorbar(x_conds[ci], means[ci], yerr=cis[ci],
                        fmt="none", ecolor="#555555",
                        elinewidth=0.7, capsize=2.5, capthick=0.7, zorder=4)
            ax.text(x_conds[ci], means[ci],
                    f"{means[ci]:.1f}",
                    ha="center", va="bottom", fontsize=7,
                    fontweight="bold", color="black", zorder=6)

        # Individual TP dots + labels
        for ci, cond in enumerate(COND_ORDER):
            jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=N_TPS)
            ax.scatter(x_conds[ci] + jitter, vals[ci],
                       s=28, color=COND_COLORS[cond],
                       edgecolors="white", linewidths=0.5,
                       alpha=0.35, zorder=5)
            for j, (xj, yj) in enumerate(zip(x_conds[ci] + jitter, vals[ci])):
                if yj > 0:
                    tp_short = complete_tp_names[j].replace("TP", "")
                    ax.text(xj, yj + 0.08, tp_short,
                            ha="center", va="bottom",
                            fontsize=4.5, color=COND_COLORS[cond],
                            alpha=0.9, fontweight="bold", zorder=6)

        # Wilcoxon brackets (Holm correction, k=3)
        raw_ps  = [wilcoxon_safe(vals[i], vals[j]) for (i, j) in pairs]
        adj_ps  = holm_correct(raw_ps)
        pvals   = {pair: adj_ps[idx] for idx, pair in enumerate(pairs)}

        # Use shared max across rows if provided (so both rows are comparable)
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

        # Axes cosmetics
        top_y = bracket_y[(0, 2)] + tick_h * 3.5
        ax.set_ylim(0, top_y)
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(x_conds)
        ax.set_xticklabels([f"{c}\n(N={n_drives[c]})" for c in COND_ORDER],
                           fontsize=7.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.3, lw=0.7, zorder=0)
        ax.set_facecolor("#f9f9f9")
        ax.tick_params(labelsize=8)
        pass  # no per-panel legend

    # Row label on leftmost axis
    axes_row[0].set_ylabel(
        f"{row_label}\n\nEvent count per TP\n(total across intersections)",
        fontsize=8, labelpad=6)


def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    # ── Pass 1: collect risky + non-risky traces for every TP/condition ───────
    global_phase_durs   = {ph_id: [] for ph_id in PHASES}
    global_phase_dists  = {ph_id: [] for ph_id in PHASES}
    all_risky    = {}   # {tp_name: {cond: [traces]}}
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

            # Risky
            tr_r, pd, pdist = build_traces(str(fp), risk_flags,
                                           skip_seg_indices=skip_segs,
                                           risk_value=1)
            # Non-risky (no bad-segment exclusion needed — those segs are risky)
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

    # Time-based x_full (from risky segments — used for detection in both rows)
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

    # ── Figure: 2 rows × 4 columns ────────────────────────────────────────────
    N_TPS = len(complete_tp_names)
    rng   = np.random.default_rng(42)

    fig, axes = plt.subplots(2, 4, figsize=(16, 10),
                             gridspec_kw={"hspace": 0.52, "wspace": 0.32})

    # Column titles (top row only)
    for ax, ev in zip(axes[0], EVENT_TYPES):
        ax.set_title(EVENT_LABELS[ev], fontsize=9, fontweight="bold", pad=6)

    plot_row(axes[0], data_risky,    complete_tp_names, all_risky,
             n_drives_risky,    "RISKY intersections",     rng, shared_maxes)
    plot_row(axes[1], data_nonrisky, complete_tp_names, all_nonrisky,
             n_drives_nonrisky, "NON-RISKY intersections", rng, shared_maxes)

    # Row background shading to visually separate rows
    for ax in axes[0]:
        ax.set_facecolor("#fff5f5")   # faint red tint for risky
    for ax in axes[1]:
        ax.set_facecolor("#f5f8ff")   # faint blue tint for non-risky

    fig.suptitle(
        f"Event counts — complete TPs only  (N={N_TPS})  |  TP5, TP8, TP14 excluded\n"
        "Bars = mean per TP  ·  error bars = 95% CI  ·  dots = individual TPs  ·  "
        "labels = TP number  ·  brackets = Wilcoxon, Holm-corrected  "
        "(* p<.05  ** p<.01  *** p<.001  ns)",
        fontsize=9.5, y=1.01
    )

    out_path = os.path.join(OUT_DIR, "GROUP_event_counts_barchart_v2.png")
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

    # ── Console p-value summary ───────────────────────────────────────────────
    pairs_ordered = [(0, 1), (0, 2), (1, 2)]
    pair_labels   = ["BL vs CB", "BL vs CA", "CB vs CA"]

    for label, data in [("RISKY", data_risky), ("NON-RISKY", data_nonrisky)]:
        print(f"\n{label}  —  Holm-corrected Wilcoxon (two-sided, k=3 per panel)")
        print(f"{'Event type':<26}  {'BL vs CB':>12}  {'BL vs CA':>12}  {'CB vs CA':>12}")
        print("-" * 70)
        for ev in EVENT_TYPES:
            vals    = [data[ev][c] for c in COND_ORDER]
            raw_ps  = [wilcoxon_safe(vals[i], vals[j]) for (i, j) in pairs_ordered]
            adj_ps  = holm_correct(raw_ps)
            row     = f"{ev:<26}"
            for p in adj_ps:
                row += f"  {p:>7.4f} {sig_stars(p):>3}"
            print(row)

    # ── Stat table PNG ────────────────────────────────────────────────────────
    save_stat_table(data_risky, data_nonrisky, pairs_ordered, pair_labels,
                    OUT_DIR)


def save_stat_table(data_risky, data_nonrisky, pairs_ordered, pair_labels,
                    out_dir):
    """
    Render a PNG table with raw p, Holm-adjusted p, significance label, and
    rank-biserial effect size r for every event × comparison × intersection type.

    Columns : one per pairwise comparison (BL vs CB, BL vs CA, CB vs CA)
    Rows    : event type × intersection type (Risky / Non-risky)
    Each cell shows:
        p_raw  = X.XXX
        p_adj  = X.XXX  (sig)
        r      = X.XX
    """
    row_sets    = [("Risky",     data_risky),
                   ("Non-risky", data_nonrisky)]
    risky_bg    = "#fff0f0"
    nonrisky_bg = "#f0f4ff"
    sig_bg      = "#ffe0e0"   # highlight for significant cells

    col_headers = pair_labels
    row_headers = []
    cell_vals   = []    # display strings
    adj_ps_grid = []    # raw adj p-values for colouring (parallel to cell_vals)
    row_colors  = []

    for ev in EVENT_TYPES:
        for seg_label, data in row_sets:
            vals    = [data[ev][c] for c in COND_ORDER]
            results = [wilcoxon_full(vals[i], vals[j]) for (i, j) in pairs_ordered]
            raw_ps  = [res[0] for res in results]
            rs      = [res[1] for res in results]
            adj_ps  = holm_correct(raw_ps)

            row_headers.append(f"{ev}\n({seg_label})")
            row_colors.append(risky_bg if seg_label == "Risky" else nonrisky_bg)
            cell_vals.append([
                f"p_raw = {raw_ps[k]:.3f}\n"
                f"p_adj = {adj_ps[k]:.3f}  {sig_stars(adj_ps[k])}\n"
                f"r     = {rs[k]:.2f}"
                for k in range(len(pairs_ordered))
            ])
            adj_ps_grid.append(adj_ps)

    n_rows = len(row_headers)
    n_cols = len(col_headers)

    fig_h = 0.85 * n_rows + 1.4
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_vals,
        rowLabels=row_headers,
        colLabels=col_headers,
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 2.8)

    # Header row
    for col in range(n_cols):
        cell = tbl[0, col]
        cell.set_facecolor("#2c2c2c")
        cell.set_text_props(color="white", fontweight="bold", fontsize=9)

    # Data cells
    for ri in range(n_rows):
        bg = row_colors[ri]
        # Slightly darker shade for even event blocks (every 2 rows)
        if (ri // 2) % 2 == 0:
            bg = bg  # keep base
        else:
            bg = "#ffe8e8" if bg == risky_bg else "#e8eeff"

        lbl_cell = tbl[ri + 1, -1]
        lbl_cell.set_facecolor(bg)
        lbl_cell.set_text_props(fontsize=8.5, fontweight="bold")

        for ci in range(n_cols):
            cell = tbl[ri + 1, ci]
            adj_p = adj_ps_grid[ri][ci]
            if adj_p < 0.05:
                cell.set_facecolor(sig_bg)
                cell.set_text_props(fontweight="bold", color="#aa0000")
            else:
                cell.set_facecolor(bg)

    fig.suptitle(
        "Pairwise Wilcoxon signed-rank tests — complete TPs (N=13)\n"
        "p_raw = uncorrected  ·  p_adj = Holm-corrected (3 comparisons per event)  ·  "
        "r = rank-biserial correlation  ·  bold red = p_adj < .05",
        fontsize=8.5, y=0.99
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, "GROUP_event_counts_stat_table_v2.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    import matplotlib
    main()
