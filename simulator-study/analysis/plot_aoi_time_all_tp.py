"""
plot_aoi_time_all_tp.py
Stacked bar chart showing % of total driving time spent in each AOI
for every participant (TP), based on glance detection applied to
ET_EstimatedIntersection_ObjectIndex.

Glance parameters:
  gap-fill   : 100 ms   (merge interruptions ≤ 100 ms between same-AOI runs)
  min duration: 150 ms   (discard runs shorter than 150 ms)

"% of driving time" = total qualifying-glance duration in that AOI ÷
                      total session time (max − min Timestamp_ms) × 100.
The small remainder to 100 % is unlabelled space above the bar and
represents sub-threshold events, between-glance saccades, and
quality-loss periods.

TPs and sessions are auto-discovered from the Simplified folder; no
hard-coded session lists needed.

Output:
    TP data/Simplified/ALL_aoi_time_per_tp.png
"""

import csv
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & parameters
# ---------------------------------------------------------------------------
BASE         = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR     = os.path.join(BASE, "TP data", "Simplified")
AOI_DESC     = os.path.join(BASE, "AOI descriptions.txt")

GAP_FILL_MS = 100
MIN_DUR_MS  = 150
AOI_COL     = "ET_EstimatedIntersection_ObjectIndex"

# ---------------------------------------------------------------------------
# AOI metadata
# ---------------------------------------------------------------------------
def load_aoi_names(path):
    names = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" not in line:
                continue
            label, _, idx_str = line.partition("=")
            try:
                names[int(idx_str.strip())] = label.strip()
            except ValueError:
                pass
    names[-1] = "Unclassified"
    return names

AOI_COLORS = {
    -1: "#cccccc",
     1: "#1f77b4",
     2: "#ff7f0e",
     3: "#2ca02c",
     4: "#d62728",
     5: "#9467bd",
     6: "#8c564b",
     7: "#e377c2",
}
STACK_ORDER = [1, 2, 3, 4, 5, 6, 7, -1]   # CENTER base, unclassified top

# ---------------------------------------------------------------------------
# Natural sort for TP folder names (TP1, TP3, … TP18)
# ---------------------------------------------------------------------------
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]

# ---------------------------------------------------------------------------
# Glance detection on the estimated AOI column
# ---------------------------------------------------------------------------
def session_aoi_glance_time(filepath):
    """
    Returns
    -------
    aoi_ms : dict {aoi_id: total_glance_duration_ms}
    session_ms : float  total session duration (max_ts - min_ts)
    n_glances  : int    total glances detected across all AOIs
    """
    ts_arr, aoi_arr = [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_arr.append(float(row["Timestamp_ms"]))
                aoi_arr.append(int(float(row[AOI_COL])))
            except (ValueError, KeyError):
                continue

    if not ts_arr:
        return {}, 0.0, 0

    ts_arr  = np.array(ts_arr,  dtype=float)
    aoi_arr = np.array(aoi_arr, dtype=int)
    n       = len(ts_arr)
    session_ms = ts_arr[-1] - ts_arr[0]

    aoi_ms   = {}
    n_glances = 0

    for target in list(range(1, 8)) + [-1]:
        in_aoi = (aoi_arr == target)

        # Find raw consecutive runs
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j]:
                    j += 1
                raw_runs.append((i, j - 1))
                i = j
            else:
                i += 1

        if not raw_runs:
            continue

        # Merge gaps ≤ gap_fill_ms
        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            if ts_arr[s] - ts_arr[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        # Apply minimum duration, sum glance times
        total = 0.0
        for s, e in merged:
            dur = ts_arr[e] - ts_arr[s]
            if dur >= MIN_DUR_MS:
                total += dur
                n_glances += 1

        if total > 0:
            aoi_ms[target] = total

    return aoi_ms, session_ms, n_glances


# ---------------------------------------------------------------------------
# Aggregate all sessions for one TP
# ---------------------------------------------------------------------------
def tp_aoi_pct(tp_dir):
    """
    Pool glance time and session time across all sessions in a TP folder.
    Returns {aoi_id: pct_of_session_time}.
    """
    files = sorted(tp_dir.glob("*_simplified.csv"))
    if not files:
        return None, 0

    total_aoi_ms = {}
    total_session_ms = 0.0
    total_glances    = 0

    for fp in files:
        aoi_ms, sess_ms, ng = session_aoi_glance_time(str(fp))
        total_session_ms += sess_ms
        total_glances    += ng
        for aoi, ms in aoi_ms.items():
            total_aoi_ms[aoi] = total_aoi_ms.get(aoi, 0.0) + ms

    if total_session_ms == 0:
        return None, 0

    pct = {aoi: ms / total_session_ms * 100
           for aoi, ms in total_aoi_ms.items()}
    return pct, total_glances


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------
def main():
    aoi_names = load_aoi_names(AOI_DESC)

    # Discover TP folders
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    tp_labels = []
    tp_pcts   = []   # list of {aoi_id: pct}

    for tp_dir in tp_dirs:
        pct, n_glances = tp_aoi_pct(tp_dir)
        if pct is None:
            print(f"  Skipping {tp_dir.name}: no simplified CSVs found")
            continue
        total_pct = sum(pct.values())
        print(f"  {tp_dir.name}: {n_glances} glances, "
              f"{total_pct:.1f}% of session time in qualifying glances")
        tp_labels.append(tp_dir.name)
        tp_pcts.append(pct)

    n_tp = len(tp_labels)
    if n_tp == 0:
        print("No data found.")
        return

    # -----------------------------------------------------------------------
    # Figure
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(max(12, n_tp * 0.85), 7))

    x = np.arange(n_tp)
    bar_w = 0.65

    for i, (tp, pct) in enumerate(zip(tp_labels, tp_pcts)):
        bottom = 0.0
        for aoi_id in STACK_ORDER:
            val = pct.get(aoi_id, 0.0)
            if val < 0.05:
                continue
            ax.bar(x[i], val, width=bar_w, bottom=bottom,
                   color=AOI_COLORS.get(aoi_id, "#999999"),
                   edgecolor="white", linewidth=0.5)
            if val >= 2.0:
                ax.text(x[i], bottom + val / 2,
                        f"{val:.1f}",
                        ha="center", va="center",
                        fontsize=6.5,
                        color="white" if val > 4 else "black",
                        fontweight="bold")
            bottom += val

        # Faint "remainder to 100%" cap so bars look complete
        remainder = 100.0 - bottom
        if remainder > 0.1:
            ax.bar(x[i], remainder, width=bar_w, bottom=bottom,
                   color="#eeeeee", edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(tp_labels, fontsize=9, rotation=30, ha="right")
    ax.set_ylabel("% of total driving time", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.6, n_tp - 0.4)
    ax.set_title(
        f"AOI Dwell Time — all participants\n"
        f"(estimated object index · gap-fill {GAP_FILL_MS} ms · "
        f"min glance {MIN_DUR_MS} ms)",
        fontsize=12
    )
    ax.grid(axis="y", alpha=0.35, linewidth=0.7)
    ax.set_facecolor("#f9f9f9")

    # Legend — AOIs in stack order (reverse so CENTER is listed first)
    patches = [
        mpatches.Patch(
            color=AOI_COLORS.get(a, "#999999"),
            label=f"{aoi_names.get(a, str(a))}  ({a})"
        )
        for a in STACK_ORDER
    ]
    remainder_patch = mpatches.Patch(color="#eeeeee",
                                     label="Sub-threshold / other")
    fig.legend(
        handles=patches + [remainder_patch],
        loc="lower center",
        ncol=5,
        fontsize=9,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.10),
        title="Area of Interest (estimated index)",
        title_fontsize=9,
    )

    out_path = os.path.join(SIMP_DIR, "ALL_aoi_time_per_tp.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
