"""
plot_aoi_glance_metrics_by_phase_risky.py

Two group-level plots split by driving phase for RISKY-BY-DESIGN intersections
(phase 3 excluded), using the same glance pipeline (gap-fill 100 ms,
min duration 150 ms) as the dwell-time scripts.

Metric 1 — Glance rate  : qualifying glances per minute of phase time
Metric 2 — Mean glance duration : mean duration (ms) of qualifying glances

NaN logic:
  Glance rate  : NaN if condition/phase absent; 0.0 if phase present but
                 no qualifying glances (participant was there, just didn't look)
  Mean duration: NaN if condition/phase absent OR no qualifying glances
                 (mean of an empty set is undefined — those participants are
                 excluded from the mean and scatter)

Outputs:
    TP data/Simplified/GROUP_aoi_glancerate_by_phase_risky.png
    TP data/Simplified/GROUP_aoi_meandur_by_phase_risky.png
"""

import csv
import os
import re
import numpy as np
from scipy import stats
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Paths & parameters ────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL       = "Driving_Phase"
N_INTERSECTIONS = 10
MIN_GAP         = 10

PHASES = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}

AOI_ORDER = [2, 1, 3, 4, 5, 6, 7, -1]
AOI_LABEL = {
    1: "CENTER", 2: "LEFT",  3: "RIGHT", 4: "DD",
    5: "CID",    6: "L.MIR", 7: "R.MIR", -1: "No AOI",
}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}


# ── Segment / risky helpers ───────────────────────────────────────────────────
def find_segments(phases, min_gap=MIN_GAP):
    raw, in_seg = [], False
    seg_start = 0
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


def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


# ── Core computation ──────────────────────────────────────────────────────────
def session_glance_metrics_by_phase_risky(filepath, risk_flags):
    """
    Returns {phase_id: {aoi: (rate_glances_per_min, mean_dur_ms)}}

    rate_glances_per_min : float  — 0.0 if no qualifying glances
    mean_dur_ms          : float  — NaN if no qualifying glances
    """
    ts_list, aoi_list, phase_list = [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
                phase_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {}

    ts_arr    = np.array(ts_list,  dtype=float)
    aoi_arr   = np.array(aoi_list, dtype=int)
    phase_arr = np.array(phase_list)

    dt_med = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap = dt_med * 3
    segs   = trim_segments(find_segments(phase_arr))

    mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            for i in range(s, e + 1):
                if phase_arr[i] in ("0", "1", "2"):
                    mask[i] = True

    ts_sel    = ts_arr[mask]
    aoi_sel   = aoi_arr[mask]
    phase_sel = phase_arr[mask]

    if len(ts_sel) < 2:
        return {}

    result = {}
    for phase_id in PHASES:
        ph_str  = str(phase_id)
        ph_mask = (phase_sel == ph_str)
        if not np.any(ph_mask):
            continue

        ph_ts  = ts_sel[ph_mask]
        ph_aoi = aoi_sel[ph_mask]
        n      = len(ph_ts)

        if n < 2:
            continue
        phase_ms = float(np.sum(np.minimum(np.diff(ph_ts), dt_cap))) + dt_med
        if phase_ms <= 0:
            continue

        phase_metrics = {}
        for target in list(range(1, 8)) + [-1]:
            in_aoi   = (ph_aoi == target)
            raw_runs = []
            i = 0
            while i < n:
                if in_aoi[i]:
                    j = i + 1
                    while j < n and in_aoi[j] and (ph_ts[j] - ph_ts[j - 1]) <= dt_cap:
                        j += 1
                    raw_runs.append((i, j - 1))
                    i = j
                else:
                    i += 1

            if not raw_runs:
                phase_metrics[target] = (0.0, np.nan)
                continue

            # Gap-fill
            merged = [[raw_runs[0][0], raw_runs[0][1]]]
            for s, e in raw_runs[1:]:
                if ph_ts[s] - ph_ts[merged[-1][1]] <= GAP_FILL_MS:
                    merged[-1][1] = e
                else:
                    merged.append([s, e])

            # Collect durations of qualifying glances
            glance_durs = []
            for s, e in merged:
                seg = ph_ts[s:e + 1]
                dur = float(np.sum(np.minimum(np.diff(seg), dt_cap))) if e > s else 0.0
                if dur >= MIN_DUR_MS:
                    glance_durs.append(dur)

            count    = len(glance_durs)
            rate     = count / (phase_ms / 60_000)          # glances per minute
            mean_dur = float(np.mean(glance_durs)) if glance_durs else np.nan
            phase_metrics[target] = (rate, mean_dur)

        result[phase_id] = phase_metrics

    return result


# ── Data collection ───────────────────────────────────────────────────────────
def collect_group_data(tp_dirs):
    """
    Returns (rate_values, dur_values, tp_names).
    Both dicts: {phase_id: {cond: {aoi: [per-participant values]}}}
    """
    rate_values = {ph: {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
                   for ph in PHASES}
    dur_values  = {ph: {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
                   for ph in PHASES}
    tp_names = []

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)

        cond_data = {}
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_data:
                continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            metrics = session_glance_metrics_by_phase_risky(str(fp), risk_flags)
            if metrics:
                cond_data[cond] = metrics

        if not cond_data:
            continue
        tp_names.append(tp_dir.name)

        for cond in COND_ORDER:
            entry = cond_data.get(cond)
            for phase_id in PHASES:
                phase_entry = entry.get(phase_id) if entry is not None else None
                for aoi in AOI_ORDER:
                    if phase_entry is None:
                        rate_values[phase_id][cond][aoi].append(np.nan)
                        dur_values[phase_id][cond][aoi].append(np.nan)
                    else:
                        r, d = phase_entry.get(aoi, (0.0, np.nan))
                        rate_values[phase_id][cond][aoi].append(r)
                        dur_values[phase_id][cond][aoi].append(d)

    return rate_values, dur_values, tp_names


# ── Shared plot function ──────────────────────────────────────────────────────
def make_figure(values, tp_names, ylabel, title_metric, out_path):
    """
    Generic 3-panel (one per phase) grouped bar chart.
    values : {phase_id: {cond: {aoi: [per-participant values]}}}
    NaN entries are excluded from means, CIs, sample counts, and scatter.
    """
    n_total = len(tp_names)
    n_phases = len(PHASES)
    fig, axes = plt.subplots(1, n_phases,
                             figsize=(n_phases * 7.5, 5.5),
                             sharey=True)

    n_aoi   = len(AOI_ORDER)
    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    spacing = bar_w * 1.1
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    x       = np.arange(n_aoi)
    rng     = np.random.default_rng(42)

    for ax, (phase_id, phase_label) in zip(axes, PHASES.items()):
        for ci, cond in enumerate(COND_ORDER):
            v_list = values[phase_id][cond]

            def valid(a):
                return [v for v in v_list[a] if not np.isnan(v)]

            ns    = np.array([len(valid(a)) for a in AOI_ORDER])
            means = np.array([np.mean(valid(a)) if valid(a) else 0.0
                              for a in AOI_ORDER])
            # Require N >= 5 for CI; pass np.nan otherwise so errorbar is suppressed
            # (N=2–4 can produce CI > mean when a single outlier dominates)
            cis   = np.array([
                stats.t.ppf(0.975, df=ns[ai] - 1)
                * np.std(valid(a), ddof=1) / np.sqrt(ns[ai])
                if ns[ai] >= 5 else np.nan
                for ai, a in enumerate(AOI_ORDER)
            ])
            # N in legend = total study participants (N varies per-AOI for duration;
            # individual bar annotations below handle per-AOI N)
            n_c = n_total
            xc  = x + offsets[ci]

            ax.bar(xc, means,
                   width=bar_w, color=COND_COLORS[cond],
                   edgecolor="white", linewidth=0.5,
                   label=f"{cond} (N={n_c})", zorder=3)

            ax.errorbar(xc, means, yerr=cis,
                        fmt="none", ecolor="black",
                        elinewidth=1.1, capsize=3, capthick=1.1, zorder=4)

            for ai, aoi in enumerate(AOI_ORDER):
                vals = valid(aoi)
                if not vals:
                    continue
                jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
                ax.scatter(xc[ai] + jitter, vals,
                           s=18, color=COND_COLORS[cond],
                           edgecolors="white", linewidths=0.4,
                           alpha=0.7, zorder=5)

            # Annotate bars with small N (< 5) so unreliable estimates are visible
            for ai, aoi in enumerate(AOI_ORDER):
                n = int(ns[ai])
                if 0 < n < 5:
                    ax.text(xc[ai], means[ai], f"n={n}",
                            ha="center", va="bottom",
                            fontsize=5.5, color=COND_COLORS[cond],
                            fontweight="bold", zorder=7, clip_on=True)

        ax.set_title(phase_label, fontsize=12, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([AOI_LABEL[a] for a in AOI_ORDER], fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlim(-0.6, n_aoi - 0.4)
        ax.set_ylim(0, None)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
        ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
        ax.set_facecolor("#f9f9f9")

        if ax is axes[0]:
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=8.5, framealpha=0.9,
                      title="Condition", title_fontsize=8.5,
                      loc="upper right")

    fig.suptitle(
        f"{title_metric} by driving phase — group level  (N={n_total})  "
        "|  RISKY intersections only  ·  phase 3 excluded\n"
        f"{AOI_COL}  ·  gap-fill {GAP_FILL_MS} ms  ·  min glance {MIN_DUR_MS} ms  "
        "·  bars = mean  ·  error bars = 95% CI  ·  dots = individual participants",
        fontsize=10, y=1.02
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    print("Collecting glance metrics (risky segments, phase 3 excluded)...")
    rate_values, dur_values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants: {n_total}  ({', '.join(tp_names)})")

    make_figure(
        values       = rate_values,
        tp_names     = tp_names,
        ylabel       = "Glance rate (glances / min)",
        title_metric = "Glance rate",
        out_path     = os.path.join(SIMP_DIR, "GROUP_aoi_glancerate_by_phase_risky.png"),
    )

    make_figure(
        values       = dur_values,
        tp_names     = tp_names,
        ylabel       = "Mean glance duration (ms)",
        title_metric = "Mean glance duration",
        out_path     = os.path.join(SIMP_DIR, "GROUP_aoi_meandur_by_phase_risky.png"),
    )


if __name__ == "__main__":
    main()
