"""
plot_aoi_dwell_group_by_phase.py
Group-level AOI dwell time split by driving phase — one subplot per phase,
all three in a single figure.

Phases (Driving_Phase column):
  0 = Pre-planning
  1 = Planning
  2 = Intersection
  (Phase 3 exists in data but is not shown — not specified)

% of phase time = total qualifying-glance duration in that AOI
                  ÷ total time spent in that phase × 100

Phase duration is computed as the sum of inter-sample intervals within the
phase (each gap capped at 3× the session median interval, so cross-phase
transitions are not counted toward phase time).

Glance detection parameters:
  column      : ET_EstimatedIntersection_ObjectIndex
  gap-fill    : 100 ms
  min duration: 150 ms

Error bars: 95% CI (t-distribution, df = N−1)
Dots:       individual participant values

Output:
    TP data/Simplified/GROUP_aoi_dwell_by_phase.png
"""

import csv
import os
import re
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & parameters
# ---------------------------------------------------------------------------
BASE        = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR    = os.path.join(BASE, "TP data", "Simplified")

GAP_FILL_MS = 100
MIN_DUR_MS  = 150
AOI_COL     = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL   = "Driving_Phase"

# ---------------------------------------------------------------------------
# Phase definitions
# ---------------------------------------------------------------------------
PHASES = {
    0: "Pre-planning",
    1: "Planning",
    2: "Intersection",
}

# ---------------------------------------------------------------------------
# AOI / condition config
# ---------------------------------------------------------------------------
AOI_ORDER = [2, 1, 3, 4, 5, 6, 7, -1]
AOI_LABEL = {
    1:  "CENTER",
    2:  "LEFT",
    3:  "RIGHT",
    4:  "DD",
    5:  "CID",
    6:  "L.MIR",
    7:  "R.MIR",
    -1: "No AOI",
}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept A": "#ff7f0e",
    "Concept B": "#4878CF",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl:
        return "Concept A"
    if "conceptb" in fl or "concept_b" in fl:
        return "Concept B"
    if "baseline" in fl:
        return "Baseline"
    return None


# ---------------------------------------------------------------------------
# Glance detection per phase → {phase: {aoi_id: pct_of_phase_time}}
# ---------------------------------------------------------------------------
def session_aoi_pct_by_phase(filepath):
    ts_list, aoi_list, phase_list = [], [], []

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
                phase_list.append(int(float(row[PHASE_COL])))
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {}

    ts_arr    = np.array(ts_list,    dtype=float)
    aoi_arr   = np.array(aoi_list,   dtype=int)
    phase_arr = np.array(phase_list, dtype=int)

    # Median inter-sample interval — defines the "normal" gap between rows
    dt_med  = float(np.median(np.diff(ts_arr)))
    dt_cap  = dt_med * 3   # gaps larger than this signal a phase/segment break

    def capped_dur(ts_seg):
        """Sum of inter-sample intervals capped at dt_cap (excludes phase-break gaps)."""
        if len(ts_seg) < 2:
            return 0.0
        return float(np.sum(np.minimum(np.diff(ts_seg), dt_cap)))

    result = {}

    for phase_id in PHASES:
        phase_mask = (phase_arr == phase_id)
        if not np.any(phase_mask):
            continue

        phase_ts  = ts_arr[phase_mask]
        phase_aoi = aoi_arr[phase_mask]

        # Phase duration: sum of capped inter-sample gaps
        phase_ms = capped_dur(phase_ts) + dt_med   # +dt_med for the last sample
        if phase_ms <= 0:
            continue

        n = len(phase_ts)
        aoi_ms = {}

        for target in list(range(1, 8)) + [-1]:
            in_aoi = (phase_aoi == target)

            # Find runs — break at any gap > dt_cap (phase-transition boundary)
            raw_runs = []
            i = 0
            while i < n:
                if in_aoi[i]:
                    j = i + 1
                    while j < n and in_aoi[j] and (phase_ts[j] - phase_ts[j-1]) <= dt_cap:
                        j += 1
                    raw_runs.append((i, j - 1))
                    i = j
                else:
                    i += 1
            if not raw_runs:
                continue

            # Merge gaps ≤ GAP_FILL_MS (only real gaps, not phase-break gaps)
            merged = [[raw_runs[0][0], raw_runs[0][1]]]
            for s, e in raw_runs[1:]:
                gap = phase_ts[s] - phase_ts[merged[-1][1]]
                if gap <= GAP_FILL_MS:
                    merged[-1][1] = e
                else:
                    merged.append([s, e])

            # Apply minimum duration — use capped sum to exclude phase-break gaps
            total = 0.0
            for s, e in merged:
                dur = capped_dur(phase_ts[s:e + 1])
                if dur >= MIN_DUR_MS:
                    total += dur

            if total > 0:
                aoi_ms[target] = total

        pct = {aoi: ms / phase_ms * 100 for aoi, ms in aoi_ms.items()}
        result[phase_id] = pct

    return result


# ---------------------------------------------------------------------------
# Collect per-condition, per-phase data for one TP folder
# Returns {cond: {phase_id: {aoi_id: pct}}}
# ---------------------------------------------------------------------------
def tp_data(tp_dir):
    result = {}
    for fp in sorted(tp_dir.glob("*_simplified.csv")):
        cond = detect_condition(fp.name)
        if cond is None or cond in result:
            continue
        phase_pcts = session_aoi_pct_by_phase(str(fp))
        if phase_pcts:
            result[cond] = phase_pcts
    return result


# ---------------------------------------------------------------------------
# Collect group data
# values[phase_id][cond][aoi] = [val_tp1, val_tp2, ...]
# ---------------------------------------------------------------------------
def collect_group_data(tp_dirs):
    values = {
        ph: {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
        for ph in PHASES
    }
    tp_names = []

    for tp_dir in tp_dirs:
        data = tp_data(tp_dir)
        if not data:
            continue
        tp_names.append(tp_dir.name)

        for cond in COND_ORDER:
            cond_entry = data.get(cond)
            for phase_id in PHASES:
                phase_entry = cond_entry.get(phase_id, {}) if cond_entry else {}
                for aoi in AOI_ORDER:
                    if cond_entry is not None:
                        values[phase_id][cond][aoi].append(
                            phase_entry.get(aoi, 0.0)
                        )

    return values, tp_names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants: {n_total}  ({', '.join(tp_names)})")

    # -----------------------------------------------------------------------
    # Figure — 3 subplots side by side
    # -----------------------------------------------------------------------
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
            means  = np.array([np.mean(v_list[a]) if v_list[a] else 0.0
                                for a in AOI_ORDER])
            cis    = np.array([
                stats.t.ppf(0.975, df=len(v_list[a]) - 1)
                * np.std(v_list[a], ddof=1) / np.sqrt(len(v_list[a]))
                if len(v_list[a]) > 1 else 0.0
                for a in AOI_ORDER
            ])
            n_c = len(v_list[AOI_ORDER[0]])
            xc  = x + offsets[ci]

            # Bars
            ax.bar(xc, means,
                   width=bar_w,
                   color=COND_COLORS[cond],
                   edgecolor="white", linewidth=0.5,
                   label=f"{cond} (N={n_c})",
                   zorder=3)

            # Error bars (95% CI)
            ax.errorbar(xc, means, yerr=cis,
                        fmt="none",
                        ecolor="black", elinewidth=1.1,
                        capsize=3, capthick=1.1,
                        zorder=4)

            # Individual dots
            for ai, aoi in enumerate(AOI_ORDER):
                vals = v_list[aoi]
                if not vals:
                    continue
                jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
                ax.scatter(xc[ai] + jitter, vals,
                           s=18, color=COND_COLORS[cond],
                           edgecolors="white", linewidths=0.4,
                           alpha=0.7, zorder=5)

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
            ax.set_ylabel("Dwell time (% of driving)", fontsize=10)

        # Per-phase legend (first subplot only, others share via figure legend)
        if ax is axes[0]:
            ax.legend(fontsize=8.5, framealpha=0.9,
                      title="Condition", title_fontsize=8.5,
                      loc="upper right")

    fig.suptitle(
        f"Dwell time per AOI by driving phase — group level  (N={n_total})\n"
        f"ET_EstimatedIntersection_ObjectIndex  ·  "
        f"gap-fill {GAP_FILL_MS} ms  ·  min glance {MIN_DUR_MS} ms  ·  "
        f"bars = mean  ·  error bars = 95% CI  ·  dots = individual participants",
        fontsize=10, y=1.02
    )

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_dwell_by_phase.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
