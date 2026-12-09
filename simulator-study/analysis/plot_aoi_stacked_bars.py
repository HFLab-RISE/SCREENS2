"""
plot_aoi_stacked_bars.py
Stacked bar charts comparing ET_IntersectionObjectIndex (Direct) vs
ET_EstimatedIntersection_ObjectIndex (Estimated) across conditions.

AOI labels are read from 'AOI descriptions.txt' in the study folder.

Usage:
    python plot_aoi_stacked_bars.py
    (edit TP / SESSIONS near the bottom to switch participant)

Output:
    TP data/Simplified/<TP>/<TP>_aoi_stacked_bars.png
"""

import csv
import os
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")
AOI_DESC = os.path.join(BASE, "AOI descriptions.txt")

# ---------------------------------------------------------------------------
# Read AOI descriptions from file
# ---------------------------------------------------------------------------
def load_aoi_names(path):
    """Parse 'AOI descriptions.txt' → {index_int: label_str}."""
    names = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: "CENTER = 1" or "LEFT_MIRROR = 6" etc.
            if "=" in line:
                parts = line.split("=")
                label = parts[0].strip()
                try:
                    idx = int(parts[1].strip())
                    names[idx] = label
                except ValueError:
                    pass
    names[-1] = "Unclassified"
    return names

# ---------------------------------------------------------------------------
# Colours — consistent with other plot scripts
# ---------------------------------------------------------------------------
AOI_COLORS = {
    -1: "#cccccc",   # grey        – unclassified
     1: "#1f77b4",   # blue        – CENTER
     2: "#ff7f0e",   # orange      – LEFT
     3: "#2ca02c",   # green       – RIGHT
     4: "#d62728",   # red         – DD
     5: "#9467bd",   # purple      – CID
     6: "#8c564b",   # brown       – LEFT_MIRROR
     7: "#e377c2",   # pink        – RIGHT_MIRROR
}

# Stack order: CENTER forms the base, smaller AOIs on top, unclassified last
STACK_ORDER = [1, 2, 3, 4, 5, 6, 7, -1]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def count_aoi(filepath, col_name):
    """Return {aoi_int: count} for all rows in the simplified CSV."""
    counts = collections.Counter()
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = row.get(col_name, "")
            try:
                counts[int(float(val))] += 1
            except (ValueError, TypeError):
                counts[-1] += 1
    return counts


def counts_to_pct(counts):
    """Convert raw counts to percentage of total."""
    total = sum(counts.values())
    if total == 0:
        return {k: 0.0 for k in counts}
    return {k: v / total * 100 for k, v in counts.items()}

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_stacked_bars(tp, sessions, aoi_names, out_dir):
    """
    One figure, three subplots (one per condition).
    Each subplot: two stacked bars — Direct (left) and Estimated (right).
    """
    n_cond = len(sessions)
    fig, axes = plt.subplots(1, n_cond, figsize=(5 * n_cond, 7),
                             sharey=True)
    if n_cond == 1:
        axes = [axes]

    fig.suptitle(
        f"{tp}  –  AOI Distribution: Direct vs Estimated Object Index\n"
        f"(% of all ET rows per session)",
        fontsize=13, y=1.01
    )

    bar_w   = 0.38
    x_pos   = {"Direct": 0.30, "Estimated": 0.70}
    x_ticks = [x_pos["Direct"], x_pos["Estimated"]]

    for ax, (tp_folder, fname, cond_label) in zip(axes, sessions):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)

        direct_pct    = counts_to_pct(count_aoi(filepath, "ET_IntersectionObjectIndex"))
        estimated_pct = counts_to_pct(count_aoi(filepath, "ET_EstimatedIntersection_ObjectIndex"))

        for col_label, pcts, xc in [
            ("Direct",    direct_pct,    x_pos["Direct"]),
            ("Estimated", estimated_pct, x_pos["Estimated"]),
        ]:
            bottom = 0.0
            for aoi_id in STACK_ORDER:
                val = pcts.get(aoi_id, 0.0)
                if val == 0:
                    continue
                ax.bar(xc, val, width=bar_w, bottom=bottom,
                       color=AOI_COLORS.get(aoi_id, "#999999"),
                       edgecolor="white", linewidth=0.6)

                # Label segments that are wide enough to read
                if val >= 1.5:
                    ax.text(xc, bottom + val / 2,
                            f"{val:.1f}%",
                            ha="center", va="center",
                            fontsize=7, color="white" if val > 3 else "black",
                            fontweight="bold")
                bottom += val

        ax.set_title(cond_label, fontsize=11, pad=8)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(["Direct", "Estimated"], fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3, linewidth=0.7)
        ax.set_facecolor("#f9f9f9")

        if ax is axes[0]:
            ax.set_ylabel("% of ET rows", fontsize=10)

    # Shared legend (reverse stack order so CENTER is at top = visually first)
    legend_order = STACK_ORDER[::-1]
    patches = [
        mpatches.Patch(
            color=AOI_COLORS.get(a, "#999999"),
            label=f"{aoi_names.get(a, str(a))}  (idx {a})"
        )
        for a in legend_order
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=4,
        fontsize=9,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.07),
        title="Area of Interest",
        title_fontsize=9,
    )

    out_path = os.path.join(out_dir, f"{tp}_aoi_stacked_bars.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Config — edit here to switch TP
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    aoi_names = load_aoi_names(AOI_DESC)
    print("AOI names loaded:", aoi_names)

    TP       = "TP3"
    SESSIONS = [
        ("TP3", "001_TP3_conceptB_260415_simplified.csv",  "Concept B"),
        ("TP3", "002_TP3_baseline_260415_simplified.csv",  "Baseline"),
        ("TP3", "003_TP3_conceptA_260415_simplified.csv",  "Concept A"),
    ]

    out_dir = os.path.join(SIMP_DIR, TP)
    os.makedirs(out_dir, exist_ok=True)
    plot_stacked_bars(TP, SESSIONS, aoi_names, out_dir)
    print("Done.")
