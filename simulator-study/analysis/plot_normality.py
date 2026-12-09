"""
plot_normality.py
Normality assessment for AOI dwell time distributions.

Figure 1 — Histogram + fitted normal curve + KDE
Figure 2 — Q-Q plots with Shapiro-Wilk p-value

Layout: 8 rows (AOIs) × 3 columns (conditions), one panel per combination.
N per panel ≈ 14-16 participants.

Data: ET_EstimatedIntersection_ObjectIndex, gap-fill 100 ms, min glance 150 ms
      (same pipeline as plot_aoi_dwell_group.py)

Outputs:
    TP data/Simplified/NORMALITY_histogram.png
    TP data/Simplified/NORMALITY_qqplot.png
"""

import csv
import os
import re
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & parameters
# ---------------------------------------------------------------------------
BASE        = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR    = os.path.join(BASE, "TP data", "Simplified")

GAP_FILL_MS = 100
MIN_DUR_MS  = 150
AOI_COL     = "ET_EstimatedIntersection_ObjectIndex"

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

# ---------------------------------------------------------------------------
# Helpers  (identical to plot_aoi_dwell_group.py)
# ---------------------------------------------------------------------------
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


def session_aoi_pct(filepath):
    ts_list, aoi_list = [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
            except (ValueError, KeyError):
                continue
    if not ts_list:
        return {}
    ts_arr     = np.array(ts_list,  dtype=float)
    aoi_arr    = np.array(aoi_list, dtype=int)
    n          = len(ts_arr)
    session_ms = ts_arr[-1] - ts_arr[0]
    if session_ms == 0:
        return {}
    aoi_ms = {}
    for target in list(range(1, 8)) + [-1]:
        in_aoi   = (aoi_arr == target)
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j]: j += 1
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
    return {aoi: ms / session_ms * 100 for aoi, ms in aoi_ms.items()}


def collect_group_data(tp_dirs):
    """Returns {cond: {aoi: [val_per_tp]}}"""
    values   = {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
    for tp_dir in tp_dirs:
        for fp in sorted(tp_dir.glob("*_simplified.csv")):
            cond = detect_condition(fp.name)
            if cond is None:
                continue
            pct = session_aoi_pct(str(fp))
            if not pct:
                continue
            for aoi in AOI_ORDER:
                values[cond][aoi].append(pct.get(aoi, 0.0))
    return values


# ---------------------------------------------------------------------------
# Figure 1 — Histogram + normal curve + KDE
# ---------------------------------------------------------------------------
def plot_histograms(values, out_dir):
    n_aoi  = len(AOI_ORDER)
    n_cond = len(COND_ORDER)
    fig, axes = plt.subplots(n_aoi, n_cond,
                             figsize=(n_cond * 3.8, n_aoi * 2.6),
                             squeeze=False)

    for row, aoi in enumerate(AOI_ORDER):
        for col, cond in enumerate(COND_ORDER):
            ax    = axes[row][col]
            data  = np.array(values[cond][aoi])
            color = COND_COLORS[cond]
            n     = len(data)

            if n < 4 or np.std(data) == 0:
                ax.text(0.5, 0.5, "insufficient data",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="grey")
                _label_panel(ax, aoi, cond, row, col)
                continue

            # Histogram (density=True so it's on the same scale as the curves)
            n_bins = max(5, int(np.ceil(np.log2(n) + 1)))   # Sturges
            ax.hist(data, bins=n_bins, density=True,
                    color=color, alpha=0.35,
                    edgecolor="white", linewidth=0.5)

            x = np.linspace(data.min() - 0.5 * data.std(),
                            data.max() + 0.5 * data.std(), 300)

            # Fitted normal curve
            mu, sigma = np.mean(data), np.std(data, ddof=1)
            ax.plot(x, stats.norm.pdf(x, mu, sigma),
                    color=color, linewidth=1.8,
                    linestyle="-", label="Normal fit")

            # KDE
            kde = stats.gaussian_kde(data, bw_method="scott")
            ax.plot(x, kde(x),
                    color="black", linewidth=1.4,
                    linestyle="--", label="KDE")

            # Shapiro-Wilk
            sw_stat, sw_p = stats.shapiro(data)
            p_str = f"p={sw_p:.3f}" if sw_p >= 0.001 else "p<0.001"
            ax.text(0.97, 0.95, f"SW {p_str}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.5,
                    color="#cc0000" if sw_p < 0.05 else "#333333",
                    fontweight="bold" if sw_p < 0.05 else "normal")

            _label_panel(ax, aoi, cond, row, col)

    # Column headers (condition)
    for col, cond in enumerate(COND_ORDER):
        axes[0][col].set_title(cond, fontsize=11,
                               fontweight="bold", pad=6,
                               color=COND_COLORS[cond])

    # Legend (top-right panel)
    axes[0][-1].plot([], [], color="grey", lw=1.8, ls="-",  label="Normal fit")
    axes[0][-1].plot([], [], color="black", lw=1.4, ls="--", label="KDE")
    axes[0][-1].legend(fontsize=7.5, loc="upper right", framealpha=0.9)

    fig.suptitle(
        "Dwell time normality — Histogram + Normal fit + KDE\n"
        f"(Shapiro-Wilk p shown; red = significant deviation p<0.05)",
        fontsize=11, y=1.005
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, "NORMALITY_histogram.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2 — Q-Q plots
# ---------------------------------------------------------------------------
def plot_qqplots(values, out_dir):
    n_aoi  = len(AOI_ORDER)
    n_cond = len(COND_ORDER)
    fig, axes = plt.subplots(n_aoi, n_cond,
                             figsize=(n_cond * 3.0, n_aoi * 2.4),
                             squeeze=False)

    for row, aoi in enumerate(AOI_ORDER):
        for col, cond in enumerate(COND_ORDER):
            ax    = axes[row][col]
            data  = np.array(values[cond][aoi])
            color = COND_COLORS[cond]

            if len(data) < 4 or np.std(data) == 0:
                ax.text(0.5, 0.5, "insufficient data",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="grey")
                _label_panel(ax, aoi, cond, row, col)
                continue

            # scipy probplot returns (theoretical_quantiles, ordered_values), fit line
            (theoretical_q, ordered_vals), (slope, intercept, r) = \
                stats.probplot(data, dist="norm")

            # Reference line (perfect normal)
            q_min, q_max = theoretical_q[0], theoretical_q[-1]
            ax.plot([q_min, q_max],
                    [slope * q_min + intercept, slope * q_max + intercept],
                    color="black", linewidth=1.2, linestyle="--", zorder=2)

            # Data points
            ax.scatter(theoretical_q, ordered_vals,
                       s=22, color=color,
                       edgecolors="white", linewidths=0.4,
                       alpha=0.9, zorder=3)

            # R² and Shapiro-Wilk
            sw_stat, sw_p = stats.shapiro(data)
            p_str = f"p={sw_p:.3f}" if sw_p >= 0.001 else "p<0.001"
            ax.text(0.97, 0.05,
                    f"R²={r**2:.3f}\nSW {p_str}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.5,
                    color="#cc0000" if sw_p < 0.05 else "#333333",
                    fontweight="bold" if sw_p < 0.05 else "normal")

            _label_panel(ax, aoi, cond, row, col)
            if row == n_aoi - 1:
                ax.set_xlabel("Theoretical quantiles", fontsize=7)
            if col == 0:
                ax.set_ylabel("Sample quantiles", fontsize=7)

    for col, cond in enumerate(COND_ORDER):
        axes[0][col].set_title(cond, fontsize=11,
                               fontweight="bold", pad=6,
                               color=COND_COLORS[cond])

    fig.suptitle(
        "Dwell time normality — Q-Q plots\n"
        "(Shapiro-Wilk p and R² shown; red = significant deviation p<0.05)",
        fontsize=11, y=1.005
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, "NORMALITY_qqplot.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Shared axis labelling helper
# ---------------------------------------------------------------------------
def _label_panel(ax, aoi, cond, row, col):
    color = COND_COLORS[cond]
    ax.tick_params(labelsize=6.5)
    ax.set_facecolor("#f9f9f9")
    ax.grid(alpha=0.25, linewidth=0.5)
    if col == 0:
        ax.set_ylabel(AOI_LABEL[aoi], fontsize=8,
                      fontweight="bold", color="#444444")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )
    print("Collecting dwell time data...")
    values = collect_group_data(tp_dirs)
    n_tps  = len(tp_dirs)
    print(f"  {n_tps} TP folders found.")

    print("Plotting histograms...")
    plot_histograms(values, SIMP_DIR)

    print("Plotting Q-Q plots...")
    plot_qqplots(values, SIMP_DIR)

    print("Done.")


if __name__ == "__main__":
    main()
