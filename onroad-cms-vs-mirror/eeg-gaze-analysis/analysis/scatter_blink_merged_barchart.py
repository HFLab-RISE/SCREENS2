"""
Bar chart with SEM of Blink Rate and Mean Blink Duration per condition — TP1-TP10.
Two versions: paired t-test and Wilcoxon signed-rank test.
Uses merged CSVs, ET_EyelidOpening column.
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
COL = "ET_EyelidOpening"
SAMPLE_RATE_HZ = 60.0
BLINK_MIN_MS = 50
BLINK_MAX_MS = 1000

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


def detect_blinks(eyelid_vals, timestamps_sec):
    median_opening = np.median(eyelid_vals)
    blink_thresh = median_opening * 0.5
    in_blink = eyelid_vals < blink_thresh
    blink_durations = []
    in_b = False
    b_start_idx = 0
    for bi in range(len(in_blink)):
        if in_blink[bi] and not in_b:
            b_start_idx = bi
            in_b = True
        elif not in_blink[bi] and in_b:
            dur_ms = (bi - b_start_idx) / SAMPLE_RATE_HZ * 1000.0
            if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                blink_durations.append(dur_ms)
            in_b = False
    return blink_durations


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

rate_arrays = {g: [] for g in GROUPS}
dur_arrays  = {g: [] for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=["Timestamp", COL])
    eyl = df[df[COL].notna()].copy()
    eyl_vals = pd.to_numeric(eyl[COL], errors="coerce").values
    eyl_ts = eyl["Timestamp"].values / 1000.0
    valid = ~np.isnan(eyl_vals)
    eyl_vals, eyl_ts = eyl_vals[valid], eyl_ts[valid]
    if len(eyl_vals) < 100:
        continue
    blink_durs = detect_blinks(eyl_vals, eyl_ts)
    drive_dur_min = (eyl_ts[-1] - eyl_ts[0]) / 60.0
    blink_rate = len(blink_durs) / drive_dur_min if drive_dur_min > 0 else 0
    mean_dur = np.mean(blink_durs) if blink_durs else 0
    g = f"{d['condition']} D{d['drive']}"
    rate_arrays[g].append(blink_rate)
    dur_arrays[g].append(mean_dur)
    print(f"  {d['name']}: rate={blink_rate:.1f}/min, dur={mean_dur:.0f} ms")


# ── Generate bar charts (parametric + non-parametric) ───────────────
plot_configs = [
    ("Blink Rate",          rate_arrays, "Blinks / min"),
    ("Mean Blink Duration", dur_arrays,  "Duration (ms)"),
]

test_configs = [
    ("Paired t-test",              "ttest",    "Blink_barchart_ttest.png"),
    ("Wilcoxon signed-rank test",  "wilcoxon", "Blink_barchart_wilcoxon.png"),
]

for test_name, test_type, out_fname in test_configs:
    print(f"\n--- {test_name} ---")
    bar_width = 0.6

    # ── Phase 1: collect t-test p-values per cluster (n=4) for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _cluster_ps = {}  # cluster_key -> list of (full_key, p)
        for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
            for gi_a, gi_b in COMPARISON_PAIRS:
                vals_a = data_arrays[GROUPS[gi_a]]
                vals_b = data_arrays[GROUPS[gi_b]]
                if len(vals_a) >= 2 and len(vals_b) >= 2:
                    _, p = stats.ttest_rel(vals_a, vals_b)
                    _cluster_key = plot_idx
                    _full_key = (plot_idx, 0, gi_a, gi_b)
                    _cluster_ps.setdefault(_cluster_key, []).append((_full_key, p))
        for _cluster_key, _items in _cluster_ps.items():
            _ps = [_it[1] for _it in _items]
            _adjs = holm_bonferroni(np.array(_ps))
            for (_full_key, _), _adj in zip(_items, _adjs):
                adj_map[_full_key] = float(_adj)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
        ax = axes[plot_idx]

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

        # ── Significance brackets ──
        brackets = []
        for gi_a, gi_b in COMPARISON_PAIRS:
            vals_a = data_arrays[GROUPS[gi_a]]
            vals_b = data_arrays[GROUPS[gi_b]]
            if len(vals_a) < 2 or len(vals_b) < 2:
                continue

            if test_type == "ttest":
                t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
            else:
                try:
                    w_stat, p_val = stats.wilcoxon(vals_a, vals_b)
                except ValueError:
                    continue

            label = sig_label(p_val)
            if label is None:
                print(f"  {title} | {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} (n.s.)")
                continue

            span = abs(gi_b - gi_a)
            p_adj = adj_map.get((plot_idx, 0, gi_a, gi_b))
            disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
            brackets.append((span, gi_a, gi_b, disp, p_val))
            print(f"  {title} | {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} {label}")

        brackets.sort(key=lambda b: (b[0], b[4]))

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
                   label=f"{g} (n={len(rate_arrays[g])})")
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
        f"Blink Metrics (ET_EyelidOpening) - TP1-TP10  |  Mean \u00b1 SEM\n"
        f"Blink: 50-1000 ms closure below 50% median  |  "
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
