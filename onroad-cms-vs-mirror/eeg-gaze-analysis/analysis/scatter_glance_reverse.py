"""
Scatter, box plot, and bar chart of Glance Count, Mean Glance Duration, Dwell Time
for Left & Right mirrors — REVERSE SECTION — TP1-TP10.
Uses merged CSVs, START_REVERSE/END_REVERSE markers, ET_IntersectionObjectIndex column.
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
COL = "ET_IntersectionObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_NAN_SAMPLES = 5
MIN_GLANCE_MS = 50.0

LEFT_LABELS  = {"Left (class 2)", "Left (class 4)"}
RIGHT_LABELS = {"Right (class 2)", "Right (class 4)"}
COMBINED_MAP = {}
for lbl in LEFT_LABELS:  COMBINED_MAP[lbl] = "Left"
for lbl in RIGHT_LABELS: COMBINED_MAP[lbl] = "Right"

AOI_ORDER = ["Left", "Right"]

CMS_COLOR    = "#E91E8C"
MIRROR_COLOR = "#FF8C00"
CMS_D2_COLOR = "#C0157A"
MIR_D2_COLOR = "#CC7000"

TPS_TO_INCLUDE = [f"TP{i}" for i in range(1, 11)]
GROUPS = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]
GROUP_COLORS  = [CMS_COLOR, MIRROR_COLOR, CMS_D2_COLOR, MIR_D2_COLOR]
GROUP_MARKERS = ["o", "o", "s", "s"]

COMPARISON_PAIRS = [
    (0, 1), (2, 3), (0, 2), (1, 3),
]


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


# ── Helpers ─────────────────────────────────────────────────────────
def extract_reverse_section(df):
    """Return rows between START_REVERSE and END_REVERSE markers."""
    event_col = "EventMarker"
    if event_col not in df.columns:
        return None
    start = df[df[event_col] == "START_REVERSE"]
    end = df[df[event_col] == "END_REVERSE"]
    if len(start) == 0 or len(end) == 0:
        return None
    return df.loc[start.index[0]:end.index[0]].copy()


def compute_glance_info(series):
    vals = series.values
    durations = {}
    run_len = 0
    nan_run = 0
    prev_lbl = None

    def flush(lbl, length):
        if lbl is not None and length > 0:
            dur_ms = length / SAMPLE_RATE_HZ * 1000.0
            if dur_ms >= MIN_GLANCE_MS:
                durations.setdefault(lbl, []).append(dur_ms)

    for v in vals:
        if pd.isna(v) or v == "":
            nan_run += 1
            continue
        if nan_run > 0:
            if nan_run >= MIN_NAN_SAMPLES:
                flush(prev_lbl, run_len)
                prev_lbl = None
                run_len = 0
            nan_run = 0
        combined = COMBINED_MAP.get(str(v))
        if combined == prev_lbl:
            run_len += 1
        else:
            flush(prev_lbl, run_len)
            prev_lbl = combined
            run_len = 1 if combined is not None else 0
            if combined is None:
                prev_lbl = None
    flush(prev_lbl, run_len)
    return durations


def sig_label(p):
    if p < 0.001:   return "***"
    elif p < 0.01:  return "**"
    elif p < 0.05:  return "*"
    return None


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

# ── Compute glance metrics per reverse section ──────────────────────
group_glances = {g: {} for g in GROUPS}

for d in drives:
    df = pd.read_csv(d["path"], low_memory=False, usecols=["Timestamp", COL, "EventMarker"])
    rev = extract_reverse_section(df)
    if rev is None or len(rev) < 10:
        print(f"  {d['name']}: no reverse section")
        continue
    dur_s = (rev["Timestamp"].max() - rev["Timestamp"].min()) / 1000.0
    glances = compute_glance_info(rev[COL])
    g = f"{d['condition']} D{d['drive']}"
    tp = d["tp"]
    group_glances[g][tp] = {lbl: glances.get(lbl, []) for lbl in AOI_ORDER}
    n_left = len(glances.get("Left", []))
    n_right = len(glances.get("Right", []))
    print(f"  {d['name']}: {dur_s:.0f}s, Left={n_left}, Right={n_right}")

# Build per-TP metric arrays
count_by_tp    = {g: {lbl: {} for lbl in AOI_ORDER} for g in GROUPS}
duration_by_tp = {g: {lbl: {} for lbl in AOI_ORDER} for g in GROUPS}
dwell_by_tp    = {g: {lbl: {} for lbl in AOI_ORDER} for g in GROUPS}

count_arrays    = {g: {lbl: [] for lbl in AOI_ORDER} for g in GROUPS}
duration_arrays = {g: {lbl: [] for lbl in AOI_ORDER} for g in GROUPS}
dwell_arrays    = {g: {lbl: [] for lbl in AOI_ORDER} for g in GROUPS}
tp_labels       = {g: [] for g in GROUPS}

for g in GROUPS:
    for tp in sorted(group_glances[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        tp_labels[g].append(tp.replace("TP", ""))
        for lbl in AOI_ORDER:
            durs = group_glances[g][tp].get(lbl, [])
            c = len(durs) if durs else np.nan
            m = np.mean(durs) if durs else np.nan
            dw = sum(durs) / 1000.0 if durs else np.nan
            count_arrays[g][lbl].append(c)
            duration_arrays[g][lbl].append(m)
            dwell_arrays[g][lbl].append(dw)
            count_by_tp[g][lbl][tp] = c
            duration_by_tp[g][lbl][tp] = m
            dwell_by_tp[g][lbl][tp] = dw

METRICS = [
    ("Glance Count",         count_arrays,    count_by_tp,    "Count"),
    ("Mean Glance Duration", duration_arrays, duration_by_tp, "Duration (ms)"),
    ("Dwell Time",           dwell_arrays,    dwell_by_tp,    "Time (s)"),
]

OUT_DIR = os.path.join(BASE_DIR, "All TPs")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# 1. SCATTER PLOT
# ══════════════════════════════════════════════════════════════════════
print("\n=== Scatter Plot ===")
n_aoi = len(AOI_ORDER)
group_width = len(GROUPS) + 2.0
jitter_spread = 0.15

fig, axes = plt.subplots(1, 3, figsize=(22, 8))
for plot_idx, (title, data_arrays, _, ylabel) in enumerate(METRICS):
    ax = axes[plot_idx]
    for gi, g in enumerate(GROUPS):
        n_tp = len(tp_labels[g])
        if n_tp == 0:
            continue
        for ai, lbl in enumerate(AOI_ORDER):
            raw_vals = data_arrays[g][lbl]
            raw_tps = tp_labels[g]
            valid = [(v, t) for v, t in zip(raw_vals, raw_tps) if not np.isnan(v)]
            if not valid:
                continue
            vals = [v for v, _ in valid]
            tps = [t for _, t in valid]
            x_base = ai * group_width + gi
            np.random.seed(42 + gi * 100 + ai)
            x_jittered = x_base + np.random.uniform(-jitter_spread, jitter_spread, len(vals))
            ax.scatter(x_jittered, vals, color=GROUP_COLORS[gi],
                       marker=GROUP_MARKERS[gi], s=60, alpha=0.7,
                       edgecolors="white", linewidth=0.5, zorder=3)
            for xi, yi, tp_num in zip(x_jittered, vals, tps):
                ax.annotate(tp_num, (xi, yi), fontsize=7, fontweight="bold",
                            color=GROUP_COLORS[gi], ha="center", va="bottom",
                            xytext=(0, 4), textcoords="offset points", zorder=4)
            mean_val = np.mean(vals)
            ax.scatter(x_base, mean_val, color=GROUP_COLORS[gi],
                       marker="D", s=120, edgecolors="black", linewidth=1.2, zorder=5)
        ax.scatter([], [], color=GROUP_COLORS[gi], marker=GROUP_MARKERS[gi],
                   s=60, edgecolors="white", label=f"{g} (n={n_tp})")
    ax.scatter([], [], color="gray", marker="D", s=120, edgecolors="black",
               linewidth=1.2, label="Mean")
    x_ticks = [i * group_width + (len(GROUPS) - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(AOI_ORDER, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig.suptitle(
    "REVERSE SECTION \u2014 Glance Metrics (ET_IntersectionObjectIndex)\n"
    "Left & Right Mirrors (Class 2 + 4 Combined) \u2014 TP1-TP10",
    fontsize=15, fontweight="bold", y=1.01,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "Glance_scatter_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 2. BOX PLOT (with Wilcoxon p-values)
# ══════════════════════════════════════════════════════════════════════
print("\n=== Box Plot ===")
fig, axes = plt.subplots(1, 3, figsize=(22, 9))
for plot_idx, (title, data_arrays, data_by_tp, ylabel) in enumerate(METRICS):
    ax = axes[plot_idx]
    bp_data = []
    bp_labels_list = []
    bp_colors = []
    # Box positions: for each AoI, 4 groups side by side
    # box index = ai * n_groups + gi  (0-based), matplotlib positions are 1-based
    n_groups = len(GROUPS)
    for ai, lbl in enumerate(AOI_ORDER):
        for gi, g in enumerate(GROUPS):
            vals = [v for v in data_arrays[g][lbl] if not np.isnan(v)]
            bp_data.append(vals)
            bp_labels_list.append(f"{g}\n{lbl}")
            bp_colors.append(GROUP_COLORS[gi])
    bp = ax.boxplot(bp_data, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="black", markeredgecolor="black", markersize=6))
    for patch, color in zip(bp["boxes"], bp_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xticklabels(bp_labels_list, fontsize=8, rotation=45, ha="right")
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    # ── Wilcoxon significance brackets per AoI cluster ──
    for ai, lbl in enumerate(AOI_ORDER):
        brackets = []
        for gi_a, gi_b in COMPARISON_PAIRS:
            tp_a = data_by_tp[GROUPS[gi_a]][lbl]
            tp_b = data_by_tp[GROUPS[gi_b]][lbl]
            common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
            va = [tp_a[t] for t in common if not np.isnan(tp_a[t]) and not np.isnan(tp_b[t])]
            vb = [tp_b[t] for t in common if not np.isnan(tp_a[t]) and not np.isnan(tp_b[t])]
            if len(va) < 3:
                continue
            try:
                _, p_val = stats.wilcoxon(va, vb)
            except ValueError:
                continue
            label = sig_label(p_val)
            # Box positions are 1-based: ai * n_groups + gi + 1
            x1 = ai * n_groups + gi_a + 1
            x2 = ai * n_groups + gi_b + 1
            if label:
                brackets.append((abs(gi_b - gi_a), x1, x2, label, p_val))
            else:
                # Show n.s. p-values too for transparency
                brackets.append((abs(gi_b - gi_a), x1, x2, f"p={p_val:.2f}", p_val))

        brackets.sort(key=lambda b: (b[0], b[4]))
        # Find max y in this AoI cluster for bracket placement
        cluster_boxes = [bp_data[ai * n_groups + gi] for gi in range(n_groups)]
        cluster_max = max((max(b) if b else 0 for b in cluster_boxes), default=0)
        step = cluster_max * 0.08 if cluster_max > 0 else 1
        h = cluster_max * 0.02 if cluster_max > 0 else 0.2
        y_base = cluster_max + step * 0.6
        for bi, (span, x1, x2, label, p_val) in enumerate(brackets):
            y = y_base + bi * step
            color = "black" if sig_label(p_val) else "gray"
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color,
                    linewidth=0.8, zorder=6)
            ax.text((x1 + x2) / 2, y + h, label, ha="center", va="bottom",
                    fontsize=7, fontweight="bold" if sig_label(p_val) else "normal",
                    color=color, zorder=6)

    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * 1.15)

fig.suptitle(
    "REVERSE SECTION \u2014 Glance Metrics (Box Plot)\n"
    "Left & Right Mirrors \u2014 TP1-TP10  |  Wilcoxon signed-rank test",
    fontsize=15, fontweight="bold", y=1.01,
)
plt.tight_layout()
out = os.path.join(OUT_DIR, "Glance_boxplot_reverse.png")
plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved: {out}")

# ══════════════════════════════════════════════════════════════════════
# 3. BAR CHARTS (t-test + Wilcoxon)
# ══════════════════════════════════════════════════════════════════════
test_configs = [
    ("Paired t-test",             "ttest",    "Glance_barchart_ttest_reverse.png"),
    ("Wilcoxon signed-rank test", "wilcoxon", "Glance_barchart_wilcoxon_reverse.png"),
]

bar_width = 0.18
group_spacing = 1.0

for test_name, test_type, out_fname in test_configs:
    print(f"\n=== Bar Chart: {test_name} ===")
    fig, axes = plt.subplots(1, 3, figsize=(22, 9))

    # ── Phase 1: collect t-test p-values per cluster (n=4) for Holm correction ──
    adj_map = {}
    if test_type == "ttest":
        _cluster_ps = {}  # cluster_key -> list of (full_key, p)
        for _plot_idx, (_title, _data_arrays, _data_by_tp, _ylabel) in enumerate(METRICS):
            for _ai, _lbl in enumerate(AOI_ORDER):
                for _gi_a, _gi_b in COMPARISON_PAIRS:
                    _tp_a = _data_by_tp[GROUPS[_gi_a]][_lbl]
                    _tp_b = _data_by_tp[GROUPS[_gi_b]][_lbl]
                    _common = sorted(set(_tp_a.keys()) & set(_tp_b.keys()))
                    _va = [_tp_a[t] for t in _common if not np.isnan(_tp_a[t]) and not np.isnan(_tp_b[t])]
                    _vb = [_tp_b[t] for t in _common if not np.isnan(_tp_a[t]) and not np.isnan(_tp_b[t])]
                    if len(_va) < 3:
                        continue
                    _, _p = stats.ttest_rel(_va, _vb)
                    _cluster_key = (_plot_idx, _ai)
                    _full_key = (_plot_idx, _ai, _gi_a, _gi_b)
                    _cluster_ps.setdefault(_cluster_key, []).append((_full_key, _p))
        for _cluster_key, _items in _cluster_ps.items():
            _ps = [_it[1] for _it in _items]
            _adjs = holm_bonferroni(np.array(_ps))
            for (_full_key, _), _adj in zip(_items, _adjs):
                adj_map[_full_key] = float(_adj)

    for plot_idx, (title, data_arrays, data_by_tp, ylabel) in enumerate(METRICS):
        ax = axes[plot_idx]
        bar_positions = {}
        bar_tops = {}
        n_groups = len(GROUPS)

        for ai, lbl in enumerate(AOI_ORDER):
            for gi, g in enumerate(GROUPS):
                vals = [v for v in data_arrays[g][lbl] if not np.isnan(v)]
                if not vals:
                    continue
                mean_val = np.mean(vals)
                sem_val = stats.sem(vals) if len(vals) > 1 else 0
                pos = ai * group_spacing + (gi - (n_groups - 1) / 2) * bar_width
                ax.bar(pos, mean_val, width=bar_width, color=GROUP_COLORS[gi],
                       alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
                ax.errorbar(pos, mean_val, yerr=sem_val, color="black",
                            capsize=4, capthick=1.2, linewidth=1.2, zorder=4, fmt="none")
                bar_positions[(ai, gi)] = pos
                bar_tops[(ai, gi)] = mean_val + sem_val

        # Significance brackets (TP-paired)
        for ai, lbl in enumerate(AOI_ORDER):
            brackets = []
            for gi_a, gi_b in COMPARISON_PAIRS:
                tp_a = data_by_tp[GROUPS[gi_a]][lbl]
                tp_b = data_by_tp[GROUPS[gi_b]][lbl]
                common = sorted(set(tp_a.keys()) & set(tp_b.keys()))
                va = [tp_a[t] for t in common if not np.isnan(tp_a[t]) and not np.isnan(tp_b[t])]
                vb = [tp_b[t] for t in common if not np.isnan(tp_a[t]) and not np.isnan(tp_b[t])]
                if len(va) < 3:
                    continue
                if test_type == "ttest":
                    _, p_val = stats.ttest_rel(va, vb)
                else:
                    try:
                        _, p_val = stats.wilcoxon(va, vb)
                    except ValueError:
                        continue
                label = sig_label(p_val)
                x1 = bar_positions.get((ai, gi_a))
                x2 = bar_positions.get((ai, gi_b))
                if x1 is None or x2 is None:
                    continue
                n_p = len(va)
                if label:
                    p_adj = adj_map.get((plot_idx, ai, gi_a, gi_b))
                    disp = f"{label}\np={p_val:.3f} / adj={p_adj:.3f}" if p_adj is not None else label
                    brackets.append((abs(gi_b - gi_a), x1, x2, disp, p_val))
                    print(f"  {title} | {lbl}: {GROUPS[gi_a]} vs {GROUPS[gi_b]} p={p_val:.4f} {label} (n={n_p})")
                else:
                    print(f"  {title} | {lbl}: {GROUPS[gi_a]} vs {GROUPS[gi_b]} p={p_val:.4f} n.s. (n={n_p})")

            brackets.sort(key=lambda b: (b[0], b[4]))
            cluster_max = max((bar_tops.get((ai, gi), 0) for gi in range(n_groups)), default=0)
            step = cluster_max * 0.07
            h = cluster_max * 0.02
            y_base = cluster_max + step * 0.5
            for bi, (span, x1, x2, label, p_val) in enumerate(brackets):
                draw_sig_bracket(ax, x1, x2, y_base + bi * step, h, label)

        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[gi], alpha=0.75,
                   edgecolor="white", label=f"{g} (n={len(tp_labels[g])})")
                   for gi, g in enumerate(GROUPS)]
        ax.legend(handles=handles, fontsize=8, loc="upper right")
        ax.set_xticks([i * group_spacing for i in range(n_aoi)])
        ax.set_xticklabels(AOI_ORDER, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ylim = ax.get_ylim()
        ax.set_ylim(ylim[0], ylim[1] * 1.15)

    suptitle_suffix = "\nHolm-Bonferroni per cluster (n=4, adj)" if test_type == "ttest" else ""
    fig.suptitle(
        f"REVERSE SECTION \u2014 Glance Metrics \u2014 TP1-TP10  |  Mean \u00b1 SEM\n"
        f"{test_name}: * p<0.05  ** p<0.01  *** p<0.001{suptitle_suffix}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, out_fname)
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {out}")

print("\nDone!")
