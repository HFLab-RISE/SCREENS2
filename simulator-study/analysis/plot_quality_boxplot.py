"""
plot_quality_boxplot.py
Box plot version of the ET quality group distributions figure.

Box = IQR (Q25–Q75)
Whiskers = 1.5 × IQR
Median line inside box
Diamond (◇) = group mean
Error bar = 95% CI on the mean
Dots = individual participants (jittered)

Metrics:
  ET_GazeDirectionQuality
  ET_PupilDiameterQuality
  ET_EyelidOpeningQuality

Output:
    TP data/Simplified/QUALITY_group_boxplot.png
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
# Paths
# ---------------------------------------------------------------------------
BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")

# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
QUAL_METRICS = [
    ("ET_GazeDirectionQuality", "Gaze Direction Quality"),
    ("ET_PupilDiameterQuality", "Pupil Diameter Quality"),
    ("ET_EyelidOpeningQuality", "Eyelid Opening Quality"),
]

# ---------------------------------------------------------------------------
# Condition config
# ---------------------------------------------------------------------------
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


def session_quality(filepath):
    cols = [m[0] for m in QUAL_METRICS]
    data = {c: [] for c in cols}
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for col in cols:
                try:
                    data[col].append(float(row[col]))
                except (ValueError, KeyError, TypeError):
                    pass
    result = {}
    for col in cols:
        arr = np.array(data[col])
        if len(arr) == 0:
            result[col] = {"pct_valid": 0.0, "mean_valid": np.nan}
            continue
        valid      = arr[arr > 0]
        result[col] = {
            "pct_valid":  len(valid) / len(arr),
            "mean_valid": float(np.mean(valid)) if len(valid) > 0 else np.nan,
        }
    return result


def collect_all(tp_dirs):
    per_tp   = {}
    tp_names = []
    for tp_dir in tp_dirs:
        cond_data = {}
        for fp in sorted(tp_dir.glob("*_simplified.csv")):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_data:
                continue
            cond_data[cond] = session_quality(str(fp))
        if cond_data:
            per_tp[tp_dir.name] = cond_data
            tp_names.append(tp_dir.name)
    return per_tp, tp_names


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    per_tp, tp_names = collect_all(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants: {n_total}")

    n_metrics = len(QUAL_METRICS)
    fig, axes = plt.subplots(1, n_metrics,
                             figsize=(n_metrics * 3.8, 5.5),
                             sharey=True)

    rng     = np.random.default_rng(42)
    n_cond  = len(COND_ORDER)
    gap     = 0.15          # gap between condition groups within a panel
    pos_off = np.linspace(-(n_cond - 1) / 2 * gap,
                           (n_cond - 1) / 2 * gap, n_cond)

    for ax, (col, label) in zip(axes, QUAL_METRICS):
        x_tick_pos   = []
        x_tick_label = []

        for ci, cond in enumerate(COND_ORDER):
            vals     = []
            dot_tps  = []
            for tp in tp_names:
                entry = per_tp[tp].get(cond, {}).get(col)
                if entry and not np.isnan(entry["mean_valid"]):
                    vals.append(entry["mean_valid"])
                    dot_tps.append(tp.replace("TP", ""))   # just the number
            if len(vals) < 3:
                continue

            vals  = np.array(vals)
            pos   = ci
            color = COND_COLORS[cond]

            # --- Box plot ---
            bp = ax.boxplot(
                vals,
                positions=[pos],
                widths=0.45,
                showfliers=False,
                patch_artist=True,
                medianprops=dict(color="black", linewidth=2.0),
                boxprops=dict(facecolor=color, alpha=0.35,
                              edgecolor=color, linewidth=1.4),
                whiskerprops=dict(color=color, linewidth=1.3, linestyle="--"),
                capprops=dict(color=color, linewidth=1.5),
            )

            # --- Individual dots (jittered) + TP labels ---
            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(pos + jitter, vals,
                       s=28, color=color,
                       edgecolors="white", linewidths=0.5,
                       alpha=0.85, zorder=4)
            for j, (v, tp_num) in enumerate(zip(vals, dot_tps)):
                ax.text(pos + jitter[j] + 0.02, v,
                        tp_num,
                        fontsize=5.5, va="center", ha="left",
                        color=color, alpha=0.9, zorder=5)

            # --- Mean diamond ---
            mn = np.mean(vals)
            ax.scatter(pos, mn,
                       s=90, marker="D",
                       color="white", edgecolors=color,
                       linewidths=2.0, zorder=6)

            x_tick_pos.append(pos)
            x_tick_label.append(cond)

        ax.set_title(label, fontsize=10, fontweight="bold", pad=5)
        ax.set_xticks(x_tick_pos)
        ax.set_xticklabels(x_tick_label, fontsize=9, rotation=15, ha="right")
        ax.set_ylim(0.2, 1.0)
        ax.grid(axis="y", alpha=0.3, linewidth=0.6, zorder=0)
        ax.set_facecolor("#f9f9f9")
        if ax is axes[0]:
            ax.set_ylabel("Mean quality (valid rows only)", fontsize=9.5)

    # Legend
    legend_handles = [
        mpatches.Patch(color=COND_COLORS[c], alpha=0.5, label=c)
        for c in COND_ORDER
    ] + [
        plt.Line2D([0], [0], color="black", linewidth=2.0,
                   label="Median"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
                   markeredgecolor="black", markersize=8,
                   markeredgewidth=1.8, linestyle="none",
                   label="Mean"),
    ]
    fig.legend(handles=legend_handles,
               loc="lower center", ncol=len(legend_handles),
               fontsize=9, framealpha=0.95,
               bbox_to_anchor=(0.5, -0.12),
               title="Condition  /  Statistics", title_fontsize=9)

    fig.suptitle(
        f"ET Quality Distributions — group level  (N={n_total})\n"
        "box = IQR  ·  whiskers = 1.5×IQR  ·  line = median  ·  "
        "◇ = mean  ·  dots = participants",
        fontsize=10, y=1.02
    )

    fig.tight_layout()
    out_path = os.path.join(SIMP_DIR, "QUALITY_group_boxplot.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
