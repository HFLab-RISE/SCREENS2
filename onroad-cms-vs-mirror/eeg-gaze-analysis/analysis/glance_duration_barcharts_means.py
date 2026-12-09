"""
Glance duration — bar charts of mean glance duration per TP and at group level.

Outputs (saved to All TPs/Bar Charts/):
  per_tp_barcharts_means.png     — 2×5 grid, one subplot per TP (TP1-TP10),
                                   4 bars per subplot (CMS D1/D2, Mirror D1/D2),
                                   bar height = mean glance duration (ms),
                                   error bars = ±1 SD of individual glance durations.
  combined_barchart_means.png    — single plot, group-level means across TP1-10,
                                   error bars = 95% CI (t-dist, df=9),
                                   individual TP dots overlaid.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 100
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}

AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",
    ("CMS",    "2"): "#E91E63",
    ("Mirror", "1"): "#FFAB40",
    ("Mirror", "2"): "#E65100",
}
LABELS = {
    ("CMS",    "1"): "CMS D1",
    ("CMS",    "2"): "CMS D2",
    ("Mirror", "1"): "Mirror D1",
    ("Mirror", "2"): "Mirror D2",
}
BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS = [f"TP{i}" for i in range(1, 11)]
GAP_FILL_MS = 75   # bridge No-AoI interruptions shorter than this


# ── Helpers ───────────────────────────────────────────────────────────────


def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    """Bridge No AoI/NaN runs <= max_gap_ms flanked by the same mirror AOI."""
    vals = np.array(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    i    = 0
    while i < n:
        if pd.isna(vals[i]) or str(vals[i]).strip() == "No AoI":
            j = i + 1
            while j < n and (pd.isna(vals[j]) or str(vals[j]).strip() == "No AoI"):
                j += 1
            gap_dur = ts[j - 1] - ts[i]
            prev_v  = str(vals[i - 1]).strip() if i > 0 else ""
            next_v  = str(vals[j]).strip()     if j < n else ""
            if gap_dur <= max_gap_ms and prev_v in MIRROR_VALS and next_v == prev_v:
                vals[i:j] = prev_v
            i = j
        else:
            i += 1
    return vals

def drive_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def get_durations(aoi_vals, timestamps):
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    durs   = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= MIN_GAZE_MS:
            durs.append(dur)
    return durs


# ── Collect individual glances and compute per-TP means + SEM ────────────

mean_ms = {}
sd_ms  = {}

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            mean_ms[(tp, cond, drv)] = np.nan
            sd_ms[(tp, cond, drv)]  = np.nan
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = drive_section_mask(df)
        df_d = df.loc[mask].reset_index(drop=True)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        durs = get_durations(aoi_filled, df_d["Timestamp"].values)
        if durs:
            a = np.array(durs)
            mean_ms[(tp, cond, drv)] = np.mean(a)
            sd_ms[(tp, cond, drv)]  = np.std(a, ddof=1)
        else:
            mean_ms[(tp, cond, drv)] = np.nan
            sd_ms[(tp, cond, drv)]  = np.nan


# ══════════════════════════════════════════════════════════════════════════
# FIGURE — Per-TP bar charts (mean glance duration, 2×5 grid)
# ══════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 5, figsize=(22, 8), sharey=True)
fig.suptitle(
    "Mean mirror glance duration per participant (TP1–10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  error bars = ±1 SD",
    fontsize=13, y=1.01
)

x_pos = np.arange(len(BAR_KEYS))
bar_width = 0.45

for idx, tp in enumerate(TP_LABELS):
    ax = axes[idx // 5][idx % 5]

    heights = np.array([mean_ms[(tp, cond, drv)] for cond, drv in BAR_KEYS], dtype=float)
    sds     = np.array([sd_ms[(tp, cond, drv)]   for cond, drv in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]

    err_lo = np.minimum(sds, heights)   # clamp lower bar at 0
    err_hi = sds
    bars = ax.bar(x_pos, heights, width=bar_width, color=colors, alpha=0.55,
                  edgecolor="white", linewidth=0.6,
                  yerr=[err_lo, err_hi],
                  error_kw=dict(ecolor="black", elinewidth=1.0,
                                capsize=3, capthick=1.0, zorder=5))

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Mean duration (ms)", fontsize=9)

plt.tight_layout()

# Add value labels after layout is finalized so sharey y-limits are stable
all_means = [v for v in mean_ms.values() if not np.isnan(v)]
label_offset = (max(all_means) * 0.015) if all_means else 5

for idx, tp in enumerate(TP_LABELS):
    ax = axes[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = mean_ms[(tp, cond, drv)]
        if not np.isnan(h):
            ax.text(xi, h + label_offset, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=6.5, color="#333333")

legend_handles = [
    mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
    for k in BAR_KEYS
]
fig.legend(handles=legend_handles, loc="lower center", ncol=4,
           fontsize=10, frameon=False, title="Condition",
           title_fontsize=10, bbox_to_anchor=(0.5, 0.01))

out_path = os.path.join(out_dir, "per_tp_barcharts_means.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out_path}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Combined group-level bar chart (95% CI across TP1-10)
# ══════════════════════════════════════════════════════════════════════════

# Build matrix: rows=TPs, cols=4 conditions (one per-TP mean per cell)
mat = np.array([
    [mean_ms[(tp, cond, drv)] for cond, drv in BAR_KEYS]
    for tp in TP_LABELS
], dtype=float)   # shape (10, 4)

n_tp = mat.shape[0]
t_crit = stats.t.ppf(0.975, df=n_tp - 1)   # two-tailed 95% CI, df=9

group_means = np.nanmean(mat, axis=0)
group_sem   = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(n_tp)
ci          = t_crit * group_sem

err_lo = np.minimum(ci, group_means)   # clamp lower CI at 0
err_hi = ci

fig2, ax2 = plt.subplots(figsize=(8, 6))
fig2.suptitle(
    "Group-level mean mirror glance duration (TP1–10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  error bars = 95% CI",
    fontsize=12, y=1.01
)

colors = [AOI_COLORS[k] for k in BAR_KEYS]
bars2 = ax2.bar(x_pos, group_means, width=bar_width, color=colors, alpha=0.55,
                edgecolor="white", linewidth=0.6,
                yerr=[err_lo, err_hi],
                error_kw=dict(ecolor="black", elinewidth=1.2,
                              capsize=5, capthick=1.2, zorder=5))

# Overlay individual TP dots — same jitter per participant across all conditions
np.random.seed(7)
jit = (np.random.rand(len(TP_LABELS)) - 0.5) * 0.18
for ti, tp in enumerate(TP_LABELS):
    xs = np.arange(len(BAR_KEYS)) + jit[ti]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        v = mean_ms[(tp, cond, drv)]
        if not np.isnan(v):
            ax2.scatter(xs[xi], v, color=AOI_COLORS[key], s=40, zorder=4,
                        edgecolors="white", linewidths=0.5)
            ax2.text(xs[xi] + 0.1, v, tp,
                     va="center", fontsize=5.5, color="#555555", zorder=5)

# Value labels on top of bars
label_offset2 = max(group_means[~np.isnan(group_means)]) * 0.015
for xi, (h, ci_hi) in enumerate(zip(group_means, err_hi)):
    if not np.isnan(h):
        ax2.text(xi, h + ci_hi + label_offset2, f"{h:.0f}",
                 ha="center", va="bottom", fontsize=8, color="#333333")

ax2.set_xticks(x_pos)
ax2.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax2.set_ylabel("Mean glance duration (ms)", fontsize=11)
ax2.yaxis.grid(True, alpha=0.25, linestyle="--")
ax2.set_axisbelow(True)
ax2.set_xlim(-0.6, 3.6)

legend_handles2 = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
                   for k in BAR_KEYS]
plt.tight_layout()
fig2.subplots_adjust(bottom=0.18)
fig2.legend(handles=legend_handles2, loc="lower center", ncol=4,
            fontsize=10, frameon=False, title="Condition",
            title_fontsize=10, bbox_to_anchor=(0.5, 0.01))

out2 = os.path.join(out_dir, "combined_barchart_means.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
