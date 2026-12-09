"""
Scatter, box plot, and bar chart of EEG metrics — REVERSE SECTION.
Uses merged CSVs, START_REVERSE/END_REVERSE markers.
Only TPs with EEG data in the reverse section are included (TP99, TP100).
Metrics: Mental Workload, Relaxation, Attention, Vigilance, Stress, Drowsiness, Motion Sickness.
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

EEG_METRICS = [
    ("mental_workload", "Mental Workload"),
    ("relaxation", "Relaxation"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
    ("motion_sickness", "Motion Sickness"),
]
EEG_COLS = [c for c, _ in EEG_METRICS]

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

# Include all TPs — we'll auto-detect which have EEG
TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)] + ["TP99", "TP100"]
GROUPS = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
GROUP_COLORS  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
GROUP_MARKERS = ["o", "o", "s", "s"]

COMPARISON_PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3)]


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


def extract_reverse_section(df):
    ec = "EventMarker"
    if ec not in df.columns:
        return None
    s = df[df[ec] == "START_REVERSE"]
    e = df[df[ec] == "END_REVERSE"]
    if len(s) == 0 or len(e) == 0:
        return None
    return df.loc[s.index[0]:e.index[0]].copy()


def sig_label(p):
    if p < 0.001:   return "***"
    elif p < 0.01:  return "**"
    elif p < 0.05:  return "*"
    return None


def draw_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0, zorder=6)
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

# ── Compute mean EEG metrics per reverse section ────────────────────
# metric_by_tp[eeg_col][group][tp] = mean value
metric_by_tp = {col: {g: {} for g in GROUPS} for col in EEG_COLS}
metric_arrays = {col: {g: [] for g in GROUPS} for col in EEG_COLS}
tp_labels = {g: [] for g in GROUPS}
tp_set = {g: set() for g in GROUPS}

for d in drives:
    # Check which columns exist before loading full CSV
    cols_needed = ["Timestamp", "EventMarker"] + EEG_COLS
    df_check = pd.read_csv(d["path"], low_memory=False, nrows=1)
    cols_avail = [c for c in cols_needed if c in df_check.columns]
    if not any(c in cols_avail for c in EEG_COLS):
        continue

    df = pd.read_csv(d["path"], low_memory=False, usecols=cols_avail)
    rev = extract_reverse_section(df)
    if rev is None or len(rev) < 10:
        continue

    g = f"{d['condition']} D{d['drive']}"
    tp = d["tp"]

    # Check if any EEG data in reverse section
    has_eeg = False
    for col in EEG_COLS:
        if col not in rev.columns:
            continue
        vals = pd.to_numeric(rev[col], errors="coerce").dropna()
        if len(vals) > 0:
            has_eeg = True
            mean_val = vals.mean()
            metric_by_tp[col][g][tp] = mean_val
            metric_arrays[col][g].append(mean_val)

    if has_eeg:
        if tp not in tp_set[g]:
            tp_set[g].add(tp)
            tp_labels[g].append(tp)
        dur_s = (rev["Timestamp"].max() - rev["Timestamp"].min()) / 1000.0
        n_eeg = sum(1 for c in EEG_COLS if c in rev.columns and rev[c].notna().any())
        print(f"  {d['name']}: {dur_s:.0f}s, {n_eeg} EEG metrics available")

# Check if we have enough data
total_data = sum(len(v) for col in EEG_COLS for v in metric_arrays[col].values())
if total_data == 0:
    print("\nNo EEG data found in reverse sections. Exiting.")
    exit(0)

# Report what was found
for g in GROUPS:
    n = len(tp_labels[g])
    if n > 0:
        print(f"  {g}: {n} TPs with EEG: {tp_labels[g]}")

OUT_DIR = os.path.join(BASE_DIR, "All TPs")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# 1. SCATTER PLOT (all 7 metrics)
# ══════════════════════════════════════════════════════════════════════
print("\n=== Scatter Plot ===")
n_metrics = len(EEG_METRICS)
n_cols = 4
n_rows = 2
fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 12))
axes_flat = axes.flatten()

for mi, (col, label) in enumerate(EEG_METRICS):
    ax = axes_flat[mi]
    for gi, g in enumerate(GROUPS):
        vals = metric_arrays[col][g]
        if not vals:
            continue
        tps = tp_labels[g]
        n_tp = len(vals)
        np.random.seed(42 + gi)
        x_jittered = gi + np.random.uniform(-0.15, 0.15, n_tp)
        ax.scatter(x_jittered, vals, color=GROUP_COLORS[gi],
                   marker=GROUP_MARKERS[gi], s=60, alpha=0.7,
                   edgecolors="white", linewidth=0.5, zorder=3)
        for xi, yi, tp_name in zip(x_jittered, vals, tps):
            ax.annotate(tp_name, (xi, yi), fontsize=7, fontweight="bold",
                        color=GROUP_COLORS[gi], ha="center", va="bottom",
                        xytext=(0, 4), textcoords="offset points", zorder=4)
        if len(vals) > 0:
            ax.scatter(gi, np.mean(vals), color=GROUP_COLORS[gi],
                       marker="D", s=120, edgecolors="black", linewidth=1.2, zorder=5)
        ax.scatter([], [], color=GROUP_COLORS[gi], marker=GROUP_MARKERS[gi],
                   s=60, edgecolors="white", label=f"{g} (n={n_tp})")
    ax.scatter([], [], color="gray", marker="D", s=120, edgecolors="black",
               linewidth=1.2, label="Mean")
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS, fontsize=9, rotation=30, ha="right")
    ax.set_ylabel("Value (0-1)", fontsize=10)
    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

# Hide unused subplot
if n_metrics < n_rows * n_cols:
    for i in range(n_metrics, n_rows * n_cols):
        axes_flat[i].set_visible(False)

fig.suptitle(
    "REVERSE SECTION \u2014 EEG Metrics \u2014 TPs with available data",
    fontsize=15, fontweight="bold", y=1.01,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "EEG_scatter_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 2. BOX PLOT
# ══════════════════════════════════════════════════════════════════════
print("\n=== Box Plot (with Wilcoxon p-values) ===")
fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 12))
axes_flat = axes.flatten()

for mi, (col, label) in enumerate(EEG_METRICS):
    ax = axes_flat[mi]
    bp_data = [metric_arrays[col][g] for g in GROUPS]
    bp = ax.boxplot(bp_data, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="black", markeredgecolor="black", markersize=6))
    for patch, color in zip(bp["boxes"], GROUP_COLORS):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_xticklabels(GROUPS, fontsize=9, rotation=30, ha="right")
    ax.set_ylabel("Value (0-1)", fontsize=10)
    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)

    # ── Wilcoxon significance brackets ──
    brackets = []
    for gi_a, gi_b in COMPARISON_PAIRS:
        tp_a = metric_by_tp[col][GROUPS[gi_a]]
        tp_b = metric_by_tp[col][GROUPS[gi_b]]
        common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
        if len(common) < 3:
            continue
        va = [tp_a[t] for t in common]
        vb = [tp_b[t] for t in common]
        try:
            _, p_val = stats.wilcoxon(va, vb)
        except ValueError:
            continue
        label_sig = sig_label(p_val)
        x1 = gi_a + 1
        x2 = gi_b + 1
        if label_sig:
            brackets.append((abs(gi_b - gi_a), x1, x2, label_sig, p_val))
        else:
            brackets.append((abs(gi_b - gi_a), x1, x2, f"p={p_val:.2f}", p_val))

    brackets.sort(key=lambda b: (b[0], b[4]))
    cluster_max = max((max(v) if v else 0 for v in bp_data), default=0)
    step = cluster_max * 0.08 if cluster_max > 0 else 0.1
    h = cluster_max * 0.02 if cluster_max > 0 else 0.02
    y_base = cluster_max + step * 0.6
    for bi, (span, x1, x2, label_txt, p_val) in enumerate(brackets):
        y = y_base + bi * step
        col_c = "black" if sig_label(p_val) else "gray"
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=col_c,
                linewidth=0.8, zorder=6)
        ax.text((x1 + x2) / 2, y + h, label_txt, ha="center", va="bottom",
                fontsize=7, fontweight="bold" if sig_label(p_val) else "normal",
                color=col_c, zorder=6)

    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * 1.15)

if n_metrics < n_rows * n_cols:
    for i in range(n_metrics, n_rows * n_cols):
        axes_flat[i].set_visible(False)

fig.suptitle(
    "REVERSE SECTION \u2014 EEG Metrics (Box Plot) \u2014 TPs with available data\n"
    "Wilcoxon signed-rank test",
    fontsize=15, fontweight="bold", y=1.01,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "EEG_boxplot_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 3. BAR CHARTS (t-test + Wilcoxon)
# ══════════════════════════════════════════════════════════════════════
test_configs = [
    ("Paired t-test",             "ttest",    "EEG_barchart_ttest_reverse.png"),
    ("Wilcoxon signed-rank test", "wilcoxon", "EEG_barchart_wilcoxon_reverse.png"),
]

for test_name, test_type, out_fname in test_configs:
    print(f"\n=== Bar Chart: {test_name} ===")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 12))
    axes_flat = axes.flatten()
    bar_width = 0.6

    # ── Phase 1: collect t-test p-values per cluster (n=4) for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _cluster_ps = {}  # cluster_key -> list of (full_key, p)
        for _mi, (_col, _label_str) in enumerate(EEG_METRICS):
            for _gi_a, _gi_b in COMPARISON_PAIRS:
                _tp_a = metric_by_tp[_col][GROUPS[_gi_a]]
                _tp_b = metric_by_tp[_col][GROUPS[_gi_b]]
                _common = sorted(set(_tp_a.keys()) & set(_tp_b.keys()))
                if len(_common) < 3:
                    continue
                _va = [_tp_a[t] for t in _common]
                _vb = [_tp_b[t] for t in _common]
                try:
                    _, _p = stats.ttest_rel(_va, _vb)
                except Exception:
                    continue
                _cluster_key = _mi
                _full_key = (_mi, 0, _gi_a, _gi_b)
                _cluster_ps.setdefault(_cluster_key, []).append((_full_key, _p))
        for _cluster_key, _items in _cluster_ps.items():
            _ps = [_it[1] for _it in _items]
            _adjs = holm_bonferroni(np.array(_ps))
            for (_full_key, _), _adj in zip(_items, _adjs):
                adj_map[_full_key] = float(_adj)

    for mi, (col, label) in enumerate(EEG_METRICS):
        ax = axes_flat[mi]
        bar_tops = {}

        for gi, g in enumerate(GROUPS):
            vals = metric_arrays[col][g]
            if not vals:
                continue
            mean_val = np.mean(vals)
            sem_val = stats.sem(vals) if len(vals) > 1 else 0
            ax.bar(gi, mean_val, width=bar_width, color=GROUP_COLORS[gi],
                   alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
            ax.errorbar(gi, mean_val, yerr=sem_val, color="black",
                        capsize=5, capthick=1.2, linewidth=1.2, zorder=4, fmt="none")
            bar_tops[gi] = mean_val + sem_val

        # Significance brackets (TP-paired)
        brackets = []
        for gi_a, gi_b in COMPARISON_PAIRS:
            tp_a = metric_by_tp[col][GROUPS[gi_a]]
            tp_b = metric_by_tp[col][GROUPS[gi_b]]
            common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
            if len(common) < 3:
                continue
            va = [tp_a[t] for t in common]
            vb = [tp_b[t] for t in common]
            if test_type == "ttest":
                _, p_val = stats.ttest_rel(va, vb)
            else:
                try:
                    _, p_val = stats.wilcoxon(va, vb)
                except ValueError:
                    continue
            label_sig = sig_label(p_val)
            n_p = len(common)
            if label_sig:
                p_adj = adj_map.get((mi, 0, gi_a, gi_b))
                disp = f"{label_sig}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label_sig
                brackets.append((abs(gi_b - gi_a), gi_a, gi_b, disp, p_val))
                print(f"  {label} | {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} {label_sig} (n={n_p})")
            else:
                print(f"  {label} | {GROUPS[gi_a]} vs {GROUPS[gi_b]}: p={p_val:.4f} n.s. (n={n_p})")

        brackets.sort(key=lambda b: (b[0], b[4]))
        if bar_tops:
            cluster_max = max(bar_tops.values()) if bar_tops else 0
            step = max(cluster_max * 0.06, 0.01)
            h = max(cluster_max * 0.015, 0.003)
            y_base = cluster_max + step * 0.8
            for bi, (span, gi_a, gi_b, label_sig, p_val) in enumerate(brackets):
                draw_sig_bracket(ax, gi_a, gi_b, y_base + bi * step, h, label_sig)

        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[gi], alpha=0.75,
                   edgecolor="white", label=f"{g} (n={len(metric_arrays[col][g])})")
                   for gi, g in enumerate(GROUPS)]
        ax.legend(handles=handles, fontsize=7, loc="upper right")
        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels(GROUPS, fontsize=9, rotation=30, ha="right")
        ax.set_ylabel("Value (0-1)", fontsize=10)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
        ylim = ax.get_ylim(); ax.set_ylim(ylim[0], ylim[1] * 1.12)

    if n_metrics < n_rows * n_cols:
        for i in range(n_metrics, n_rows * n_cols):
            axes_flat[i].set_visible(False)

    suptitle_suffix = "\nHolm-Bonferroni per cluster (n=4, adj)" if test_type == "ttest" else ""
    fig.suptitle(
        f"REVERSE SECTION \u2014 EEG Metrics \u2014 Mean \u00b1 SEM\n"
        f"{test_name}: * p<0.05  ** p<0.01  *** p<0.001{suptitle_suffix}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, out_fname)
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out}")

print("\nDone!")
