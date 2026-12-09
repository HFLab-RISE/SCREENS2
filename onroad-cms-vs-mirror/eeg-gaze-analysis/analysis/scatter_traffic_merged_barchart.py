"""
Bar chart with SEM of Traffic Count metrics per condition — TP1-TP10.
Two versions: paired t-test and Wilcoxon signed-rank test.
Uses merged CSVs, VehicleCount column.
Paired tests use only TPs present in BOTH compared conditions.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ── Config ──────────────────────────────────────────────────────────
BASE_DIR = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
COL = "VehicleCount"

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)]
GROUPS = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
GROUP_COLORS  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]

COMPARISON_PAIRS = [
    (0, 1),  # CMS D1 vs Mirror D1
    (2, 3),  # CMS D2 vs Mirror D2
    (0, 2),  # CMS D1 vs CMS D2
    (1, 3),  # Mirror D1 vs Mirror D2
]

METRICS = ["Mean Vehicle Count", "% Time with Vehicles", "Mean Count When Present"]
YLABELS = ["Vehicles", "% of drive time", "Vehicles"]


def sig_label(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return None


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down correction. Returns adjusted p-values (same order as input)."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    if n == 0:
        return p_values
    order = np.argsort(p_values)
    adj = np.zeros(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj_p = min(float(p_values[idx]) * (n - rank), 1.0)
        running_max = max(running_max, adj_p)
        adj[idx] = running_max
    return adj


def draw_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black",
            linewidth=1.0, zorder=6)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom",
            fontsize=7, fontweight="bold", zorder=6)


# ── Discover & load ─────────────────────────────────────────────────
pattern = os.path.join(MERGED_DIR, "TP*_*_drive*.csv")
drives = []
for f in sorted(glob.glob(pattern)):
    fname = os.path.basename(f)
    parts = fname.replace(".csv", "").split("_")
    tp = parts[0]
    if tp not in TPS_TO_INCLUDE:
        continue
    condition = parts[1]
    drive_num = parts[2].replace("drive", "")
    drives.append({"tp": tp, "condition": condition, "drive": drive_num, "path": f,
                    "name": f"{tp} {condition} D{drive_num}"})

print(f"Found {len(drives)} merged CSV files")

# ── Compute metrics per drive, keyed by (TP, group) ────────────────
# Store as dict: metric_by_tp[metric][group][tp] = value
metric_by_tp = {m: {g: {} for g in GROUPS} for m in METRICS}
# Also keep flat arrays for bar heights
metric_arrays = {m: {g: [] for g in GROUPS} for m in METRICS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=[COL])
    vc = df[COL].dropna().values
    if len(vc) < 10:
        print(f"  {d['name']}: SKIPPED (too few samples)")
        continue

    mean_vc = np.mean(vc)
    pct_present = np.sum(vc > 0) / len(vc) * 100
    mean_when_present = np.mean(vc[vc > 0]) if np.sum(vc > 0) > 0 else 0

    g = f"{d['condition']} D{d['drive']}"
    vals_dict = {
        "Mean Vehicle Count": mean_vc,
        "% Time with Vehicles": pct_present,
        "Mean Count When Present": mean_when_present,
    }
    for m in METRICS:
        metric_by_tp[m][g][d["tp"]] = vals_dict[m]
        metric_arrays[m][g].append(vals_dict[m])

    print(f"  {d['name']}: mean={mean_vc:.2f}, present={pct_present:.1f}%, "
          f"mean_present={mean_when_present:.2f}")


# ── Generate bar charts (parametric + non-parametric) ───────────────
plot_configs = list(zip(METRICS, YLABELS))

test_configs = [
    ("Paired t-test",              "ttest",    "Traffic_barchart_ttest.png"),
    ("Wilcoxon signed-rank test",  "wilcoxon", "Traffic_barchart_wilcoxon.png"),
]

for test_name, test_type, out_fname in test_configs:
    print(f"\n--- {test_name} ---")
    bar_width = 0.6

    # ── Phase 1: collect t-test p-values per cluster (n=4) for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _cluster_ps = {}  # cluster_key -> list of (full_key, p)
        for plot_idx, (title, ylabel) in enumerate(plot_configs):
            for gi_a, gi_b in COMPARISON_PAIRS:
                g_a, g_b = GROUPS[gi_a], GROUPS[gi_b]
                tp_dict_a = metric_by_tp[title][g_a]
                tp_dict_b = metric_by_tp[title][g_b]
                common_tps = sorted(set(tp_dict_a.keys()) & set(tp_dict_b.keys()))
                if len(common_tps) >= 3:
                    vals_a = [tp_dict_a[tp] for tp in common_tps]
                    vals_b = [tp_dict_b[tp] for tp in common_tps]
                    _, p = stats.ttest_rel(vals_a, vals_b)
                    _cluster_key = plot_idx
                    _full_key = (plot_idx, 0, gi_a, gi_b)
                    _cluster_ps.setdefault(_cluster_key, []).append((_full_key, p))
        for _cluster_key, _items in _cluster_ps.items():
            _ps = [_it[1] for _it in _items]
            _adjs = holm_bonferroni(np.array(_ps))
            for (_full_key, _), _adj in zip(_items, _adjs):
                adj_map[_full_key] = float(_adj)

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    for plot_idx, (title, ylabel) in enumerate(plot_configs):
        ax = axes[plot_idx]
        data_arrays = metric_arrays[title]

        bar_positions = {}
        bar_tops = {}

        for gi, g in enumerate(GROUPS):
            vals = data_arrays[g]
            if not vals:
                continue
            mean_val = np.mean(vals)
            sem_val = stats.sem(vals) if len(vals) > 1 else 0

            ax.bar(gi, mean_val, width=bar_width, color=GROUP_COLORS[gi],
                   alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
            ax.errorbar(gi, mean_val, yerr=sem_val, color="black",
                        capsize=5, capthick=1.2, linewidth=1.2, zorder=4, fmt="none")

            bar_positions[gi] = gi
            bar_tops[gi] = mean_val + sem_val

        # ── Significance brackets (paired by TP) ──
        brackets = []
        for gi_a, gi_b in COMPARISON_PAIRS:
            g_a, g_b = GROUPS[gi_a], GROUPS[gi_b]
            tp_dict_a = metric_by_tp[title][g_a]
            tp_dict_b = metric_by_tp[title][g_b]
            # Find TPs present in both conditions
            common_tps = sorted(set(tp_dict_a.keys()) & set(tp_dict_b.keys()))
            if len(common_tps) < 3:
                print(f"  {title} | {g_a} vs {g_b}: only {len(common_tps)} paired TPs, skipped")
                continue

            vals_a = [tp_dict_a[tp] for tp in common_tps]
            vals_b = [tp_dict_b[tp] for tp in common_tps]

            if test_type == "ttest":
                t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
            else:
                try:
                    w_stat, p_val = stats.wilcoxon(vals_a, vals_b)
                except ValueError:
                    continue

            label = sig_label(p_val)
            n_paired = len(common_tps)
            if label is None:
                print(f"  {title} | {g_a} vs {g_b}: p={p_val:.4f} (n.s., n={n_paired} paired)")
                continue

            span = abs(gi_b - gi_a)
            p_adj = adj_map.get((plot_idx, 0, gi_a, gi_b))
            disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
            brackets.append((span, gi_a, gi_b, disp, p_val))
            print(f"  {title} | {g_a} vs {g_b}: p={p_val:.4f} {label} (n={n_paired} paired)")

        brackets.sort(key=lambda b: (b[0], b[4]))

        if bar_tops:
            cluster_max = max(bar_tops.values(), default=0)
            step = cluster_max * 0.06
            h = cluster_max * 0.015
            y_base = cluster_max + step * 0.8

            for bi, (span, gi_a, gi_b, label, p_val) in enumerate(brackets):
                y = y_base + bi * step
                draw_sig_bracket(ax, gi_a, gi_b, y, h, label)

        # Legend
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[gi],
                   alpha=0.75, edgecolor="white",
                   label=f"{g} (n={len(metric_arrays['Mean Vehicle Count'][g])})")
                   for gi, g in enumerate(GROUPS)]
        ax.legend(handles=handles, fontsize=9, loc="upper right")

        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels(GROUPS, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        ylim = ax.get_ylim()
        ax.set_ylim(ylim[0], ylim[1] * 1.12)

    _holm_suffix = "  |  Holm-Bonferroni per cluster (n=4, adj)" if test_type == "ttest" else ""
    fig.suptitle(
        f"Traffic Count Metrics (VehicleCount) - TP1-TP10  |  Mean \u00b1 SEM\n"
        f"Sampled at ~2 Hz  |  "
        f"{test_name}: * p<0.05  ** p<0.01  *** p<0.001{_holm_suffix}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(BASE_DIR, "All TPs", out_fname)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)

print("\nDone!")
