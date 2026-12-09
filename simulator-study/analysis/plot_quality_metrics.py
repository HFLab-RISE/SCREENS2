"""
plot_quality_metrics.py
Visualises ET data-quality metrics from the simplified CSVs.

Metrics
-------
ET_GazeDirectionQuality  – continuous 0–1 (Smart Eye confidence for gaze direction)
ET_Gaze3DQuality         – binary 0/1    (binocular vergence valid)
ET_PupilDiameterQuality  – continuous 0–1
ET_EyelidOpeningQuality  – continuous 0–1

Outputs (saved in TP data/Simplified/)
-------
QUALITY_valid_pct.png
    2×2 grid — one panel per metric — grouped bars per TP showing
    % of rows with quality > 0, broken down by condition.
    Dashed reference lines at 80 % and 95 %.

QUALITY_group_distributions.png
    Group-level summary: violin + strip plot of mean quality (when valid)
    per condition, for each metric.  Shows spread across participants.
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
# Paths
# ---------------------------------------------------------------------------
BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")

# ---------------------------------------------------------------------------
# Quality metrics to analyse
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


# ---------------------------------------------------------------------------
# Load quality data from one session file
# Returns for each metric: (pct_valid, mean_when_valid)
# ---------------------------------------------------------------------------
def session_quality(filepath):
    """
    Returns {metric_col: {'pct_valid': float, 'mean_valid': float}}
    """
    cols  = [m[0] for m in QUAL_METRICS]
    data  = {c: [] for c in cols}

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for col in cols:
                v = row.get(col, "")
                try:
                    data[col].append(float(v))
                except (ValueError, TypeError):
                    pass

    result = {}
    for col in cols:
        arr = np.array(data[col])
        if len(arr) == 0:
            result[col] = {"pct_valid": 0.0, "mean_valid": np.nan}
            continue
        valid      = arr[arr > 0]
        pct_valid  = len(valid) / len(arr)   # proportion 0–1
        mean_valid = float(np.mean(valid)) if len(valid) > 0 else np.nan
        result[col] = {"pct_valid": pct_valid, "mean_valid": mean_valid}

    return result


# ---------------------------------------------------------------------------
# Collect data across all TPs and conditions
# ---------------------------------------------------------------------------
def collect_all(tp_dirs):
    """
    Returns
    -------
    per_tp : {tp_name: {cond: {metric: {'pct_valid', 'mean_valid'}}}}
    tp_names : list (natural sort)
    """
    per_tp   = {}
    tp_names = []

    for tp_dir in tp_dirs:
        tp_name = tp_dir.name
        cond_data = {}
        for fp in sorted(tp_dir.glob("*_simplified.csv")):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_data:
                continue
            cond_data[cond] = session_quality(str(fp))
            print(f"  {tp_name} / {cond}: "
                  + "  ".join(
                      f"{m[1][:12]} {cond_data[cond][m[0]]['pct_valid']:.1f}%"
                      for m in QUAL_METRICS))

        if cond_data:
            per_tp[tp_name] = cond_data
            tp_names.append(tp_name)

    return per_tp, tp_names


# ---------------------------------------------------------------------------
# Figure 1 — % valid per TP per condition, one panel per metric
# ---------------------------------------------------------------------------
def plot_valid_pct(per_tp, tp_names, out_dir):
    n_tp   = len(tp_names)
    n_cond = len(COND_ORDER)
    bar_w  = 0.22
    spac   = bar_w * 1.08
    offs   = np.array([-(n_cond-1)/2 + i for i in range(n_cond)]) * spac
    x      = np.arange(n_tp)

    fig, axes = plt.subplots(1, len(QUAL_METRICS),
                             figsize=(max(14, n_tp * 0.9), 5.5),
                             sharey=True)
    axes_flat = np.array(axes).flatten()

    for ax, (col, label) in zip(axes_flat, QUAL_METRICS):
        for ci, cond in enumerate(COND_ORDER):
            vals = []
            for tp in tp_names:
                entry = per_tp[tp].get(cond, {}).get(col)
                vals.append(entry["pct_valid"] if entry else np.nan)

            vals = np.array(vals)
            # plot NaN positions as empty (no bar)
            valid_mask = ~np.isnan(vals)
            ax.bar(x[valid_mask] + offs[ci], vals[valid_mask],
                   width=bar_w, color=COND_COLORS[cond],
                   edgecolor="white", linewidth=0.4,
                   label=cond, zorder=3)

            # Group mean line
            group_mean = float(np.nanmean(vals))
            ax.axhline(group_mean,
                       color=COND_COLORS[cond], linewidth=1.6,
                       linestyle="-", alpha=0.85, zorder=2)
            ax.text(n_tp - 0.4, group_mean,
                    f" {group_mean:.2f}",
                    va="center", ha="left",
                    fontsize=7, color=COND_COLORS[cond],
                    fontweight="bold",
                    clip_on=False)

        # Reference lines
        ax.axhline(0.95, color="#cc0000", linewidth=0.9,
                   linestyle="--", alpha=0.7, label="0.95 reference")
        ax.axhline(0.80, color="#e07800", linewidth=0.9,
                   linestyle=":",  alpha=0.7, label="0.80 reference")

        ax.set_title(label, fontsize=11, fontweight="bold", pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels(tp_names, fontsize=8, rotation=35, ha="right")
        ax.set_ylabel("Valid samples (proportion)", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-0.6, n_tp - 0.4)
        ax.grid(axis="y", alpha=0.3, linewidth=0.6, zorder=0)
        ax.set_facecolor("#f9f9f9")

    # Shared legend
    cond_handles = [mpatches.Patch(color=COND_COLORS[c], label=c)
                    for c in COND_ORDER]
    mean_handles = [plt.Line2D([0], [0], color=COND_COLORS[c], lw=1.6,
                               linestyle="-", label=f"{c} mean")
                    for c in COND_ORDER]
    ref_handles  = [
        plt.Line2D([0], [0], color="#cc0000", lw=1.2,
                   linestyle="--", label="0.95 reference"),
        plt.Line2D([0], [0], color="#e07800", lw=1.2,
                   linestyle=":",  label="0.80 reference"),
    ]
    fig.legend(handles=cond_handles + mean_handles + ref_handles,
               loc="lower center", ncol=8, fontsize=9.5,
               framealpha=0.95, bbox_to_anchor=(0.5, -0.02),
               title="Condition  /  Reference lines", title_fontsize=9.5)


    fig.suptitle("ET Data Quality — % valid samples per participant",
                 fontsize=13, y=1.01)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "QUALITY_valid_pct.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2 — group-level distribution of mean quality (when valid)
# ---------------------------------------------------------------------------
def plot_group_distributions(per_tp, tp_names, out_dir):
    fig, axes = plt.subplots(1, len(QUAL_METRICS),
                             figsize=(len(QUAL_METRICS) * 3.8, 5.5),
                             sharey=False)

    rng = np.random.default_rng(42)

    for ax, (col, label) in zip(axes, QUAL_METRICS):
        positions = []
        all_vals  = []
        colors    = []

        x_tick_pos   = []
        x_tick_label = []

        for ci, cond in enumerate(COND_ORDER):
            vals = []
            for tp in tp_names:
                entry = per_tp[tp].get(cond, {}).get(col)
                if entry and not np.isnan(entry["mean_valid"]):
                    vals.append(entry["mean_valid"])

            if len(vals) < 3:
                continue

            vals = np.array(vals)
            pos  = ci * 1.0

            # Violin
            parts = ax.violinplot([vals], positions=[pos],
                                  widths=0.6, showmedians=False,
                                  showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(COND_COLORS[cond])
                pc.set_alpha(0.4)
                pc.set_edgecolor(COND_COLORS[cond])
                pc.set_linewidth(1.0)

            # Median line
            med = np.median(vals)
            ax.hlines(med, pos - 0.25, pos + 0.25,
                      color=COND_COLORS[cond], linewidth=2.0, zorder=4)

            # Individual dots with jitter
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(pos + jitter, vals,
                       s=22, color=COND_COLORS[cond],
                       edgecolors="white", linewidths=0.4,
                       alpha=0.8, zorder=5)

            # 95% CI error bar + mean diamond
            n_c   = len(vals)
            mn    = np.mean(vals)
            ci_hw = (stats.t.ppf(0.975, df=n_c - 1)
                     * np.std(vals, ddof=1) / np.sqrt(n_c))
            ax.errorbar(pos, mn, yerr=ci_hw,
                        fmt="none", ecolor="black",
                        elinewidth=1.2, capsize=4, capthick=1.2, zorder=6)
            ax.scatter(pos, mn,
                       s=90, marker="D",
                       color="white", edgecolors=COND_COLORS[cond],
                       linewidths=2.0, zorder=7)

            x_tick_pos.append(pos)
            x_tick_label.append(cond)

        ax.set_title(label, fontsize=9.5, fontweight="bold", pad=5)
        ax.set_xticks(x_tick_pos)
        ax.set_xticklabels(x_tick_label, fontsize=8.5, rotation=15, ha="right")
        ax.set_ylabel("Mean quality (valid rows only)", fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3, linewidth=0.6, zorder=0)
        ax.set_facecolor("#f9f9f9")

    fig.suptitle(
        "ET Quality Distributions — group level\n"
        "violin = distribution · line = median · error bar = 95% CI · dots = participants",
        fontsize=11, y=1.02)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "QUALITY_group_distributions.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    print("Loading quality data...")
    per_tp, tp_names = collect_all(tp_dirs)
    print(f"\n{len(tp_names)} participants loaded.\n")

    plot_valid_pct(per_tp, tp_names, SIMP_DIR)
    plot_group_distributions(per_tp, tp_names, SIMP_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
