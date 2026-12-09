"""
plot_aoi_dwell_group_no_phase3.py
Identical to plot_aoi_dwell_group.py but phase 3 rows are excluded
before glance detection.  Session time denominator is the total time
in phases 0-2 only (capped inter-sample sum).

Output:
    TP data/Simplified/GROUP_aoi_dwell_no_phase3.png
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

GAP_FILL_MS   = 100
MIN_DUR_MS    = 150
AOI_COL       = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL     = "Driving_Phase"
EXCLUDE_PHASE = 3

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
# Glance detection — phase 3 excluded
# Returns {aoi_id: pct_of_active_session}, total_pct, active_session_ms
# ---------------------------------------------------------------------------
def session_aoi_pct(filepath):
    ts_list, aoi_list = [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                phase = int(float(row[PHASE_COL]))
                if phase == EXCLUDE_PHASE:
                    continue
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {}, 0.0, 0.0

    ts_arr  = np.array(ts_list,  dtype=float)
    aoi_arr = np.array(aoi_list, dtype=int)
    n       = len(ts_arr)

    dt_med     = float(np.median(np.diff(ts_arr))) if n > 1 else 16.7
    dt_cap     = dt_med * 3
    session_ms = float(np.sum(np.minimum(np.diff(ts_arr), dt_cap))) + dt_med \
                 if n > 1 else 0.0
    if session_ms == 0:
        return {}, 0.0, 0.0

    aoi_ms = {}
    for target in list(range(1, 8)) + [-1]:
        in_aoi   = (aoi_arr == target)
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j] and (ts_arr[j] - ts_arr[j-1]) <= dt_cap:
                    j += 1
                raw_runs.append((i, j - 1))
                i = j
            else:
                i += 1
        if not raw_runs:
            continue

        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            if ts_arr[s] - ts_arr[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        total = 0.0
        for s, e in merged:
            seg = ts_arr[s:e + 1]
            dur = float(np.sum(np.minimum(np.diff(seg), dt_cap))) if e > s else 0.0
            if dur >= MIN_DUR_MS:
                total += dur

        if total > 0:
            aoi_ms[target] = total

    pct       = {aoi: ms / session_ms * 100 for aoi, ms in aoi_ms.items()}
    total_pct = sum(pct.values())
    return pct, total_pct, session_ms


# ---------------------------------------------------------------------------
# Per-TP and group data collection
# ---------------------------------------------------------------------------
def tp_condition_pcts(tp_dir):
    result = {}
    for fp in sorted(tp_dir.glob("*_simplified.csv")):
        cond = detect_condition(fp.name)
        if cond is None or cond in result:
            continue
        pct, total_pct, _ = session_aoi_pct(str(fp))
        if pct:
            result[cond] = {"pct": pct, "total_pct": total_pct}
    return result


def collect_group_data(tp_dirs):
    values   = {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
    tp_names = []
    for tp_dir in tp_dirs:
        cond_data = tp_condition_pcts(tp_dir)
        if not cond_data:
            continue
        tp_names.append(tp_dir.name)
        for cond in COND_ORDER:
            entry = cond_data.get(cond)
            for aoi in AOI_ORDER:
                if entry is not None:
                    values[cond][aoi].append(entry["pct"].get(aoi, 0.0))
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
    print(f"Participants included: {n_total}  ({', '.join(tp_names)})")
    for cond in COND_ORDER:
        n = len(values[cond][AOI_ORDER[0]])
        print(f"  {cond}: N = {n}")

    fig, ax = plt.subplots(figsize=(13, 6))

    n_aoi   = len(AOI_ORDER)
    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    spacing = bar_w * 1.1
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    x       = np.arange(n_aoi)
    rng     = np.random.default_rng(42)

    for ci, cond in enumerate(COND_ORDER):
        means = np.array([np.mean(values[cond][a]) if values[cond][a] else 0.0
                          for a in AOI_ORDER])
        cis   = np.array([
            stats.t.ppf(0.975, df=len(values[cond][a]) - 1)
            * np.std(values[cond][a], ddof=1) / np.sqrt(len(values[cond][a]))
            if len(values[cond][a]) > 1 else 0.0
            for a in AOI_ORDER
        ])
        n_c = len(values[cond][AOI_ORDER[0]])
        xc  = x + offsets[ci]

        ax.bar(xc, means,
               width=bar_w, color=COND_COLORS[cond],
               edgecolor="white", linewidth=0.5,
               label=f"{cond} (N={n_c})", zorder=3)

        ax.errorbar(xc, means, yerr=cis,
                    fmt="none", ecolor="black",
                    elinewidth=1.1, capsize=3, capthick=1.1, zorder=4)

        for ai, aoi in enumerate(AOI_ORDER):
            vals = values[cond][aoi]
            if not vals:
                continue
            jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
            ax.scatter(xc[ai] + jitter, vals,
                       s=18, color=COND_COLORS[cond],
                       edgecolors="white", linewidths=0.4,
                       alpha=0.7, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([AOI_LABEL[a] for a in AOI_ORDER], fontsize=10)
    ax.set_ylabel("Dwell time (% of driving)", fontsize=11)
    ax.set_xlim(-0.6, n_aoi - 0.4)
    ax.set_ylim(0, None)
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
    ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
    ax.set_facecolor("#f9f9f9")

    ax.set_title(
        f"Dwell time per AOI — group level  (N={n_total})  |  phase {EXCLUDE_PHASE} excluded\n"
        f"{AOI_COL}  ·  gap-fill {GAP_FILL_MS} ms  ·  min glance {MIN_DUR_MS} ms  ·  "
        f"bars = mean  ·  error bars = 95% CI  ·  dots = individual participants",
        fontsize=10, pad=8
    )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper right", fontsize=9.5,
              framealpha=0.9, title="Condition", title_fontsize=9.5)

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_dwell_no_phase3.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
