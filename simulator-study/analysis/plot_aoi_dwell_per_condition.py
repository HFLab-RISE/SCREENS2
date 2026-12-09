"""
plot_aoi_dwell_per_condition.py
Grouped bar chart of AOI dwell time (% of driving) per condition,
one subplot per participant — all assembled into a single figure.

Missing-data highlighting:
  Red border   + red tint    → one or more conditions have NO session file
  Orange border + amber tint → a condition's total ET coverage < LOW_COV_THRESH %
                               (sum of all qualifying-glance dwells, suggesting
                                significant tracking loss in that session)
  Both issues present        → red takes priority (more severe)

Glance detection parameters:
  column      : ET_EstimatedIntersection_ObjectIndex
  gap-fill    : 100 ms
  min duration: 150 ms

Output:
    TP data/Simplified/ALL_aoi_dwell_per_condition.png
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
BASE        = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR    = os.path.join(BASE, "TP data", "Simplified")
AOI_DESC    = os.path.join(BASE, "AOI descriptions.txt")

GAP_FILL_MS   = 100
MIN_DUR_MS    = 150
AOI_COL       = "ET_EstimatedIntersection_ObjectIndex"
LOW_COV_THRESH = 80.0   # % — flag a condition if its total dwell is below this

# ---------------------------------------------------------------------------
# AOI display configuration
# ---------------------------------------------------------------------------
AOI_ORDER = [2, 1, 3, 4, 5, 6, 7, -1]
AOI_SHORT = {
    1:  "CENTER",
    2:  "LEFT",
    3:  "RIGHT",
    4:  "DD",
    5:  "CID",
    6:  "L.MIR",
    7:  "R.MIR",
    -1: "No AOI",
}

# ---------------------------------------------------------------------------
# Condition colours
# ---------------------------------------------------------------------------
COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",   # grey
    "Concept A": "#ff7f0e",   # orange
    "Concept B": "#4878CF",   # blue
}

# Highlight palette
FLAG_MISSING  = dict(bg="#ffe5e5", border="#cc0000", lw=2.2)   # red
FLAG_LOW_COV  = dict(bg="#fff4e0", border="#e07800", lw=2.2)   # amber

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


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
# Glance detection → {aoi_id: pct}, total_pct, session_ms
# ---------------------------------------------------------------------------
def session_aoi_pct(filepath):
    ts_arr, aoi_arr = [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_arr.append(float(row["Timestamp_ms"]))
                aoi_arr.append(int(float(row[AOI_COL])))
            except (ValueError, KeyError):
                continue

    if not ts_arr:
        return {}, 0.0, 0.0

    ts_arr     = np.array(ts_arr,  dtype=float)
    aoi_arr    = np.array(aoi_arr, dtype=int)
    n          = len(ts_arr)
    session_ms = ts_arr[-1] - ts_arr[0]
    if session_ms == 0:
        return {}, 0.0, 0.0

    aoi_ms = {}

    for target in list(range(1, 8)) + [-1]:
        in_aoi = (aoi_arr == target)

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

        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            if ts_arr[s] - ts_arr[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        total = 0.0
        for s, e in merged:
            dur = ts_arr[e] - ts_arr[s]
            if dur >= MIN_DUR_MS:
                total += dur

        if total > 0:
            aoi_ms[target] = total

    pct       = {aoi: ms / session_ms * 100 for aoi, ms in aoi_ms.items()}
    total_pct = sum(pct.values())
    return pct, total_pct, session_ms


# ---------------------------------------------------------------------------
# Collect per-condition data for one TP folder
# Returns {cond: {'pct': {aoi: %}, 'total_pct': float, 'session_ms': float}}
# ---------------------------------------------------------------------------
def tp_condition_pcts(tp_dir):
    files  = sorted(tp_dir.glob("*_simplified.csv"))
    result = {}
    for fp in files:
        cond = detect_condition(fp.name)
        if cond is None:
            print(f"    Warning: cannot detect condition for {fp.name}, skipping")
            continue
        pct, total_pct, sess_ms = session_aoi_pct(str(fp))
        if not pct:
            continue
        if cond in result:
            print(f"    Warning: duplicate condition '{cond}' in {tp_dir.name} — keeping first")
            continue
        result[cond] = {"pct": pct, "total_pct": total_pct, "session_ms": sess_ms}
    return result


# ---------------------------------------------------------------------------
# Determine flags for a TP
# Returns (missing_conds, low_cov_conds)
# ---------------------------------------------------------------------------
def assess_flags(cond_data):
    expected    = set(COND_ORDER)
    present     = set(cond_data.keys())
    missing     = sorted(expected - present)
    low_cov     = sorted(
        c for c, d in cond_data.items()
        if d["total_pct"] < LOW_COV_THRESH
    )
    return missing, low_cov


# ---------------------------------------------------------------------------
# Apply highlight styling to an axes
# ---------------------------------------------------------------------------
def highlight_ax(ax, missing, low_cov):
    if missing:
        cfg = FLAG_MISSING
    elif low_cov:
        cfg = FLAG_LOW_COV
    else:
        return

    ax.set_facecolor(cfg["bg"])
    for spine in ax.spines.values():
        spine.set_edgecolor(cfg["border"])
        spine.set_linewidth(cfg["lw"])

    # Annotation lines
    lines = []
    if missing:
        lines.append(f"Missing: {', '.join(missing)}")
    for c in low_cov:
        pct = 0.0  # will be filled in caller
        lines.append(f"Low ET: {c}")

    # Text in upper-right corner
    ax.text(0.98, 0.97, "\n".join(lines),
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=6.5,
            color=FLAG_MISSING["border"] if missing else FLAG_LOW_COV["border"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2",
                      facecolor="white", alpha=0.75, linewidth=0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    load_aoi_names(AOI_DESC)   # validate file exists

    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    all_data  = []   # [(tp_name, cond_data_dict)]
    flag_log  = []   # summary for console

    for tp_dir in tp_dirs:
        cond_data = tp_condition_pcts(tp_dir)
        if not cond_data:
            print(f"  Skipping {tp_dir.name}: no usable sessions")
            continue

        missing, low_cov = assess_flags(cond_data)
        all_data.append((tp_dir.name, cond_data, missing, low_cov))

        status = []
        if missing:
            status.append(f"MISSING {missing}")
        for c in low_cov:
            status.append(f"LOW_ET {c} ({cond_data[c]['total_pct']:.1f}%)")
        tag = "  [" + "  ".join(status) + "]" if status else ""
        print(f"  {tp_dir.name}: {sorted(cond_data.keys())}{tag}")

        if status:
            flag_log.append((tp_dir.name, status))

    n_tp = len(all_data)
    if n_tp == 0:
        print("No data found.")
        return

    # -----------------------------------------------------------------------
    # Figure layout
    # -----------------------------------------------------------------------
    ncols     = 4
    nrows     = (n_tp + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4.8, nrows * 3.6),
                             sharey=True)
    axes_flat = np.array(axes).flatten()

    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    x       = np.arange(len(AOI_ORDER))
    spacing = bar_w * 1.08
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing

    for ax_i, (tp_name, cond_data, missing, low_cov) in enumerate(all_data):
        ax = axes_flat[ax_i]

        for ci, cond in enumerate(COND_ORDER):
            entry = cond_data.get(cond)
            pct   = entry["pct"] if entry else {}
            vals  = [pct.get(aoi_id, 0.0) for aoi_id in AOI_ORDER]

            # Hatch missing-condition bars so the absence is visually obvious
            hatch = "////" if entry is None else None
            color = COND_COLORS[cond] if entry is not None else "#dddddd"
            ax.bar(x + offsets[ci], vals,
                   width=bar_w, color=color,
                   hatch=hatch, edgecolor="white", linewidth=0.4,
                   label=cond)

        ax.set_title(tp_name, fontsize=10, fontweight="bold", pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [AOI_SHORT.get(a, str(a)) for a in AOI_ORDER],
            fontsize=7.5, rotation=35, ha="right"
        )
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlim(-0.55, len(AOI_ORDER) - 0.45)
        ax.grid(axis="y", alpha=0.35, linewidth=0.6, zorder=0)

        # Default background (overridden by highlight_ax if flagged)
        ax.set_facecolor("#f9f9f9")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)

        highlight_ax(ax, missing, low_cov)

        if ax_i % ncols == 0:
            ax.set_ylabel("Dwell time (% of driving)", fontsize=8)

    # Hide unused subplots
    for ax_i in range(n_tp, len(axes_flat)):
        axes_flat[ax_i].set_visible(False)

    # -----------------------------------------------------------------------
    # Title and legend
    # -----------------------------------------------------------------------
    fig.suptitle(
        "Dwell time per AOI\n"
        f"per participant  |  {AOI_COL}  |  "
        f"glance threshold {MIN_DUR_MS} ms  |  gap fill {GAP_FILL_MS} ms",
        fontsize=12, y=1.01
    )

    cond_handles = [
        mpatches.Patch(color=COND_COLORS[c], label=c)
        for c in COND_ORDER
    ]
    flag_handles = [
        mpatches.Patch(facecolor=FLAG_MISSING["bg"],
                       edgecolor=FLAG_MISSING["border"], linewidth=1.5,
                       label=f"Missing condition"),
        mpatches.Patch(facecolor=FLAG_LOW_COV["bg"],
                       edgecolor=FLAG_LOW_COV["border"], linewidth=1.5,
                       label=f"Low ET coverage (< {LOW_COV_THRESH:.0f}%)"),
    ]
    fig.legend(
        handles=cond_handles + [plt.Line2D([],[], linestyle="none")] + flag_handles,
        loc="lower center",
        ncol=5,
        fontsize=9.5,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.03),
        title="Condition  /  Data-quality flags",
        title_fontsize=9.5,
    )

    out_path = os.path.join(SIMP_DIR, "ALL_aoi_dwell_per_condition.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")

    if flag_log:
        print("\n=== Flagged participants ===")
        for tp_name, issues in flag_log:
            print(f"  {tp_name}: {' | '.join(issues)}")
    else:
        print("\nNo data-quality flags raised.")


if __name__ == "__main__":
    main()
