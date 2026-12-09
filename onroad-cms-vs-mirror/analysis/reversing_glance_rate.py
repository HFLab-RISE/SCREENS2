"""
Glance RATE during the REVERSING section — full figure set.

Section : START_REVERSE -> END_REVERSE (per merged CSV)
Metric  : n_glances / reverse_duration_min
AOI     : Left/Right class 2 & class 4  |  min 50 ms

Outputs (saved to All TPs/Reversing/):
  rate_bar_grid_rev.png         -- 2x5 grid of bar charts (glances/min per TP)
  glance_raster_grid_rev.png    -- 2x5 grid: glance dots vs elapsed time (s)
  combined_boxplot_rate_rev.png -- group-level boxplot (n=10) + ANOVA brackets
  anova_results_rate_rev.png    -- Shapiro-Wilk + rm-ANOVA + pairwise table
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines   as mlines
from scipy import stats
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- Paths -------------------------------------------------------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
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
X_POS     = [1.0, 1.6, 2.6, 3.2]   # grouped: CMS{D1,D2} | Mirror{D1,D2}
GAP_FILL_MS = 75   # bridge No-AoI interruptions shorter than this


# -- Helpers -----------------------------------------------------------------

def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    """Bridge 'No AoI'/NaN runs <= max_gap_ms flanked by the same mirror AOI."""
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


def reverse_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_REVERSE", na=False)]
    e  = df[em.str.contains("END_REVERSE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(False, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def reverse_duration_min(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_REVERSE", na=False)]
    e  = df[em.str.contains("END_REVERSE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 60000.0


def elapsed_seconds(df_rev):
    ts = df_rev["Timestamp"].values.astype(float)
    return (ts - ts[0]) / 1000.0


def get_glance_times(aoi_vals, timestamps, t_elapsed):
    """Return sorted array of elapsed times (s) at each glance start."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return np.array([])
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    times  = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        if ts[l] - ts[f] >= MIN_GAZE_MS:
            times.append(t_elapsed[f])
    return np.sort(times)


# -- Stat helpers ------------------------------------------------------------

def p_label(p):
    if pd.isna(p):  return "n.s."
    if p < 0.001:   return "p<0.001 ***"
    if p < 0.01:    return f"p={p:.3f} **"
    if p < 0.05:    return f"p={p:.3f} *"
    return "n.s."


def sig_bracket(ax, x1, x2, y, h, label, fontsize=8):
    is_sig = any(s in label for s in ["*", "**", "***"])
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=1.1 if is_sig else 0.7,
            color="black" if is_sig else "#b0b0b0",
            clip_on=False, zorder=8)
    ax.text((x1 + x2) / 2, y + h * 1.15, label,
            ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold" if is_sig else "normal",
            color="black" if is_sig else "#777777", zorder=8)


def make_boxplot(ax, data_list, colors, alpha=0.55, widths=0.45, show_fliers=False, flier_size=6,
                 positions=None):
    pos_kw = {"positions": positions} if positions is not None else {}
    bp = ax.boxplot(
        data_list, patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1),
        capprops=dict(linewidth=1),
        flierprops=dict(marker="." if show_fliers else "", markersize=flier_size,
                        markeredgewidth=0, alpha=0.4),
        widths=widths,
        **pos_kw,
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(alpha)
    if show_fliers:
        for flier, col in zip(bp["fliers"], colors):
            flier.set_markerfacecolor(col)
    return bp


# -- Load all data -----------------------------------------------------------

np.random.seed(0)
rate_data  = {}   # (tp, cond, drv) -> glances/min (float or nan)
count_data = {}   # (tp, cond, drv) -> absolute glance count (int)
raster     = {}   # (tp, cond, drv) -> sorted array of elapsed times (s)

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            rate_data[(tp, cond, drv)] = np.nan
            raster[(tp, cond, drv)]    = np.array([])
            continue
        df      = pd.read_csv(fpath, low_memory=False)
        dur_min = reverse_duration_min(df)
        mask    = reverse_section_mask(df)
        if not mask.any() or dur_min == 0:
            rate_data[(tp, cond, drv)] = np.nan
            raster[(tp, cond, drv)]    = np.array([])
            continue
        df_r = df.loc[mask].reset_index(drop=True)
        t_el = elapsed_seconds(df_r)
        aoi_filled = fill_short_gaps(df_r[AOI_COL].values,
                                     df_r["Timestamp"].values)
        times = get_glance_times(aoi_filled,
                                 df_r["Timestamp"].values, t_el)
        rate_data[(tp, cond, drv)]  = len(times) / dur_min
        count_data[(tp, cond, drv)] = len(times)
        raster[(tp, cond, drv)]     = times

legend_patches = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k])
                  for k in BAR_KEYS]

x_pos     = np.arange(len(BAR_KEYS))
bar_width = 0.6


# ============================================================================
# FIGURE 0 -- Glance rate bar charts (2x5 grid)  — glances / min
# ============================================================================

fig0, axes0 = plt.subplots(2, 5, figsize=(24, 9), sharey=True)
fig0.suptitle(
    "Mirror glance rate — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill",
    fontsize=14, y=1.01
)

all_rates   = [rate_data[(tp, c, d)] for tp in TP_LABELS
               for c, d in BAR_KEYS if not np.isnan(rate_data[(tp, c, d)])]
rate_offset = max(all_rates) * 0.015 if all_rates else 0.1

for idx, tp in enumerate(TP_LABELS):
    ax      = axes0[idx // 5][idx % 5]
    heights = np.array([rate_data[(tp, c, d)] for c, d in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]
    h_plot  = np.where(np.isnan(heights), 0, heights)

    ax.bar(x_pos, h_plot, width=bar_width, color=colors,
           alpha=0.85, edgecolor="white", linewidth=0.6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    if np.all(np.isnan(heights)):
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa", fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance rate (glances/min)", fontsize=9)

plt.tight_layout()
fig0.subplots_adjust(bottom=0.12)

for idx, tp in enumerate(TP_LABELS):
    ax = axes0[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = rate_data[(tp, cond, drv)]
        if not np.isnan(h):
            ax.text(xi, h + rate_offset, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6, color="#333333")

fig0.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))
out0 = os.path.join(out_dir, "rate_bar_grid_rev.png")
fig0.savefig(out0, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out0}")


# ============================================================================
# FIGURE 1 -- Glance count bar charts (2x5 grid)
# ============================================================================

fig1, axes1 = plt.subplots(2, 5, figsize=(24, 9), sharey=True)
fig1.suptitle(
    "Mirror glance count — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill",
    fontsize=14, y=1.01
)

all_counts   = [count_data[(tp, c, d)] for tp in TP_LABELS for c, d in BAR_KEYS]
label_offset = max(all_counts) * 0.015 if all_counts else 1

for idx, tp in enumerate(TP_LABELS):
    ax      = axes1[idx // 5][idx % 5]
    heights = np.array([count_data[(tp, c, d)] for c, d in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]

    ax.bar(x_pos, heights, width=bar_width, color=colors,
           alpha=0.85, edgecolor="white", linewidth=0.6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    if np.all(heights == 0):
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa", fontsize=9)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance count", fontsize=9)

plt.tight_layout()
fig1.subplots_adjust(bottom=0.12)

# Value labels after layout so y-limits are stable
for idx, tp in enumerate(TP_LABELS):
    ax = axes1[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = count_data[(tp, cond, drv)]
        ax.text(xi, h + label_offset, str(h),
                ha="center", va="bottom", fontsize=6, color="#333333")

fig1.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))
out1 = os.path.join(out_dir, "count_bar_grid_rev.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# ============================================================================
# FIGURE 2 -- Glance event dot raster vs elapsed time (2x5 grid)
# ============================================================================

fig2, axes2 = plt.subplots(2, 5, figsize=(28, 10))
fig2.suptitle(
    "Mirror glance events — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill  |  each dot = one glance",
    fontsize=14, y=1.01
)

np.random.seed(1)

for idx, tp in enumerate(TP_LABELS):
    ax      = axes2[idx // 5][idx % 5]
    present = [k for k in BAR_KEYS if len(raster[(tp, k[0], k[1])]) > 0]

    if not present:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa", fontsize=9)
        ax.set_title(tp, fontsize=10, fontweight="bold")
        continue

    for li, key in enumerate(BAR_KEYS):
        cond, drv = key
        col   = AOI_COLORS[key]
        times = raster[(tp, cond, drv)]
        if len(times) == 0:
            continue
        jit = (np.random.rand(len(times)) - 0.5) * 0.25
        ax.scatter(times, np.full(len(times), li) + jit,
                   color=col, s=5, alpha=0.55, linewidths=0, zorder=2)

        # n label at right edge
        xlim = ax.get_xlim()
        x_right = xlim[1] if xlim[1] > 0 else 1
        ax.text(x_right, li, f"n={len(times)}",
                va="center", ha="left", fontsize=5.5, color=col)

    ax.set_yticks(range(len(BAR_KEYS)))
    ax.set_yticklabels([LABELS[k] for k in BAR_KEYS], fontsize=6.5)
    ax.set_ylim(-0.6, len(BAR_KEYS) - 0.4)
    ax.set_xlim(left=0)
    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.xaxis.grid(True, alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    if idx // 5 == 1:
        ax.set_xlabel("Elapsed time (s)", fontsize=8)

plt.tight_layout()
fig2.subplots_adjust(bottom=0.12)
fig2.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))
out2 = os.path.join(out_dir, "glance_raster_grid_rev.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")


# ============================================================================
# ANOVA -- run before combined boxplot
# ============================================================================

mat = np.array(
    [[rate_data[(tp, cond, drv)] for cond, drv in BAR_KEYS]
     for tp in TP_LABELS],
    dtype=float
)

rows = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        v = rate_data[(tp, cond, drv)]
        rows.append({
            "subject": tp,
            "Mirror":  cond,
            "Drive":   f"D{drv}",
            "rate":    v,
        })
df_long = pd.DataFrame(rows)

aov = pg.rm_anova(
    data=df_long.dropna(subset=["rate"]),
    dv="rate", within=["Mirror", "Drive"],
    subject="subject", detailed=True,
)
ph_md = pg.pairwise_tests(
    data=df_long.dropna(subset=["rate"]),
    dv="rate", within=["Mirror", "Drive"],
    subject="subject", padjust="holm",
)
ph_dm = pg.pairwise_tests(
    data=df_long.dropna(subset=["rate"]),
    dv="rate", within=["Drive", "Mirror"],
    subject="subject", padjust="holm",
)


def _ph_p(df_ph, contrast, col, level):
    sel = df_ph[(df_ph["Contrast"] == contrast) & (df_ph[col] == level)]
    if len(sel) == 0:
        return np.nan
    pval = sel["p_corr"].values[0] if "p_corr" in sel.columns else np.nan
    return pval if not pd.isna(pval) else sel["p_unc"].values[0]


p_cms_drives = _ph_p(ph_md, "Mirror * Drive", "Mirror", "CMS")
p_mir_drives = _ph_p(ph_md, "Mirror * Drive", "Mirror", "Mirror")
p_d1_mirror  = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D1")
p_d2_mirror  = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D2")

# 4 pairwise brackets only — main effects reported in the stats table figure
brackets = [
    (X_POS[0], X_POS[1], 0,   p_cms_drives),  # CMS D1 vs CMS D2
    (X_POS[2], X_POS[3], 0,   p_mir_drives),  # Mirror D1 vs Mirror D2
    (X_POS[0], X_POS[2], 1.0, p_d1_mirror),   # CMS D1 vs Mirror D1
    (X_POS[1], X_POS[3], 1.6, p_d2_mirror),   # CMS D2 vs Mirror D2 (staggered)
]

print("\n-- rm-ANOVA on raw rate (glances/min) -- REVERSING --")
print(aov[["Source", "ddof1", "ddof2", "F", "p_unc", "p_GG_corr", "ng2"]].to_string(index=False))
print("\n-- Pairwise (Holm) --")
for name, p in [("CMS D1 vs CMS D2",      p_cms_drives),
                ("Mirror D1 vs Mirror D2", p_mir_drives),
                ("CMS D1 vs Mirror D1",    p_d1_mirror),
                ("CMS D2 vs Mirror D2",    p_d2_mirror)]:
    print(f"  {name:<28}  {p_label(p)}")


# ============================================================================
# FIGURE 3 -- Combined group-level boxplot + ANOVA brackets
# ============================================================================

fig3, ax3 = plt.subplots(figsize=(9, 8))
fig3.suptitle(
    "Group-level glance rate — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill  |  each box n=10 participants",
    fontsize=12, y=1.01
)

colors3 = [AOI_COLORS[k] for k in BAR_KEYS]
make_boxplot(ax3, [mat[:, xi] for xi in range(4)], colors3, positions=X_POS)

# Mean triangle overlay
for xi in range(4):
    valid = mat[:, xi][~np.isnan(mat[:, xi])]
    if len(valid):
        m = np.mean(valid)
        ax3.plot(X_POS[xi], m, "^", color="white",
                 markeredgecolor="black", markeredgewidth=0.9,
                 markersize=7, zorder=6)
        ax3.text(X_POS[xi], m, f"{m:.1f}",
                 ha="center", va="bottom", fontsize=6.5,
                 color="#222222", zorder=7)

# Per-TP dots with consistent jitter
np.random.seed(7)
jit = (np.random.rand(len(TP_LABELS)) - 0.5) * 0.18
for ti, tp in enumerate(TP_LABELS):
    xs = np.array(X_POS) + jit[ti]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        v = rate_data[(tp, cond, drv)]
        if not np.isnan(v):
            ax3.scatter(xs[xi], v, color=AOI_COLORS[key], s=40,
                        zorder=4, edgecolors="white", linewidths=0.5)
            ax3.text(xs[xi] + 0.13, v, tp, va="center",
                     fontsize=5.5, color="#555555", zorder=5)

ax3.set_xticks(X_POS)
ax3.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax3.set_ylabel("Glance rate (glances/min)", fontsize=11)
ax3.yaxis.grid(True, alpha=0.25, linestyle="--")
ax3.set_axisbelow(True)
ax3.set_xlim(0.5, 3.8)

ymin = np.nanmin(mat); ymax = np.nanmax(mat); yrange = ymax - ymin
h_tick = yrange * 0.025; h_step = yrange * 0.115; y_base = ymax + yrange * 0.07
ax3.set_ylim(ymin - yrange * 0.04, y_base + 2.3 * h_step)   # room for 2 bracket levels
for x1, x2, level, p in brackets:
    sig_bracket(ax3, x1, x2, y_base + level * h_step, h_tick,
                p_label(p), fontsize=7.5 if (x2 - x1) >= 1.5 else 8.0)

leg3 = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
        for k in BAR_KEYS]
leg3.append(mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                           markeredgecolor="black", markeredgewidth=0.8,
                           markersize=6, label="Mean"))
plt.tight_layout()
fig3.subplots_adjust(bottom=0.18)
fig3.legend(handles=leg3, loc="lower center", ncol=5, fontsize=10,
            frameon=False, title="Condition / marker", title_fontsize=10,
            bbox_to_anchor=(0.5, 0.03))
out3 = os.path.join(out_dir, "combined_boxplot_rate_rev.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")


# ============================================================================
# FIGURE 3b -- Outlier-dot variant (no per-TP labels)
# ============================================================================

fig3b, ax3b = plt.subplots(figsize=(9, 8))
fig3b.suptitle(
    "Group-level glance rate — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill  |  each box n=10 participants",
    fontsize=12, y=1.01
)

make_boxplot(ax3b, [mat[:, xi] for xi in range(4)], colors3, show_fliers=True, flier_size=14, positions=X_POS)

for xi in range(4):
    valid = mat[:, xi][~np.isnan(mat[:, xi])]
    if len(valid):
        m = np.mean(valid)
        ax3b.plot(X_POS[xi], m, "^", color="white",
                  markeredgecolor="black", markeredgewidth=0.9,
                  markersize=7, zorder=6)
        ax3b.text(X_POS[xi], m, f"{m:.1f}",
                  ha="center", va="bottom", fontsize=6.5,
                  color="#222222", zorder=7)

# Label outlier flier dots with TP name
for xi in range(4):
    col_data = mat[:, xi]
    q1, q3 = np.nanpercentile(col_data, 25), np.nanpercentile(col_data, 75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for ti, tp in enumerate(TP_LABELS):
        v = col_data[ti]
        if np.isnan(v): continue
        if v < lo or v > hi:
            ax3b.text(X_POS[xi] + 0.08, v, tp,
                      va='center', fontsize=5.5, color='#555555', zorder=7)

ax3b.set_xticks(X_POS)
ax3b.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax3b.set_ylabel("Glance rate (glances/min)", fontsize=11)
ax3b.yaxis.grid(True, alpha=0.25, linestyle="--")
ax3b.set_axisbelow(True)
ax3b.set_xlim(0.5, 3.8)

ymin3b = np.nanmin(mat); ymax3b = np.nanmax(mat); yrange3b = ymax3b - ymin3b
h_tick3b = yrange3b * 0.025; h_step3b = yrange3b * 0.115
y_base3b  = ymax3b + yrange3b * 0.07
ax3b.set_ylim(ymin3b - yrange3b * 0.04, y_base3b + 2.3 * h_step3b)
for x1, x2, level, p in brackets:
    sig_bracket(ax3b, x1, x2, y_base3b + level * h_step3b, h_tick3b,
                p_label(p), fontsize=7.5 if (x2 - x1) >= 1.5 else 8.0)

leg3b = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
         for k in BAR_KEYS]
leg3b.append(mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                            markeredgecolor="black", markeredgewidth=0.8,
                            markersize=6, label="Mean"))
plt.tight_layout()
fig3b.subplots_adjust(bottom=0.18)
fig3b.legend(handles=leg3b, loc="lower center", ncol=5, fontsize=10,
             frameon=False, title="Condition / marker", title_fontsize=10,
             bbox_to_anchor=(0.5, 0.03))
out3b = os.path.join(out_dir, "combined_boxplot_rate_rev_outliers.png")
fig3b.savefig(out3b, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out3b}")


# ============================================================================
# FIGURE 4 -- Statistical results table
# ============================================================================

shapiro_rows = []
for key in BAR_KEYS:
    cond, drv = key
    vals = np.array([rate_data[(tp, cond, drv)]
                     for tp in TP_LABELS
                     if pd.notna(rate_data[(tp, cond, drv)])])
    if len(vals) >= 3:
        W, p = stats.shapiro(vals)
    else:
        W, p = np.nan, np.nan
    shapiro_rows.append({
        "Condition": LABELS[key], "n": len(vals),
        "W": f"{W:.4f}" if not np.isnan(W) else "-",
        "p": (f"{p:.4f}" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else "")) if not np.isnan(p) else "-",
        "Normal?": ("yes" if p > 0.05 else "NO") if not np.isnan(p) else "-",
    })

aov_d = aov[["Source", "ddof1", "ddof2", "F", "p_GG_corr", "ng2", "eps"]].copy()
aov_d.columns = ["Source", "df1", "df2", "F", "p (GG-corr)", "ng\u00b2", "eps"]
aov_d["F"]           = aov_d["F"].apply(lambda x: f"{x:.3f}")
aov_d["p (GG-corr)"] = aov_d["p (GG-corr)"].apply(
    lambda x: f"{x:.4f}" + (" ***" if x < 0.001 else " **" if x < 0.01 else " *" if x < 0.05 else "")
    if pd.notna(x) else "-")
aov_d["ng\u00b2"] = aov_d["ng\u00b2"].apply(lambda x: f"{x:.3f}")
aov_d["eps"]      = aov_d["eps"].apply(lambda x: f"{x:.3f}")


def _fmt_p(p):
    return "-" if pd.isna(p) else f"{p:.4f}" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else "")


def _get_row(df_ph, contrast, col, level, label):
    sel = df_ph[(df_ph["Contrast"] == contrast) & (df_ph[col] == level)]
    if len(sel) == 0:
        return {"Comparison": label, "T": "-", "dof": "-",
                "p (uncorr)": "-", "p (Holm)": "-", "Hedges g": "-"}
    r = sel.iloc[0]
    return {
        "Comparison": label,
        "T":          f"{r['T']:.3f}",
        "dof":        f"{r['dof']:.1f}",
        "p (uncorr)": _fmt_p(r["p_unc"]),
        "p (Holm)":   _fmt_p(r["p_corr"]) if pd.notna(r.get("p_corr", np.nan))
                      else _fmt_p(r["p_unc"]),
        "Hedges g":   f"{r['hedges']:.3f}" if pd.notna(r.get("hedges", np.nan))
                      else "-",
    }


ph_rows = [
    _get_row(ph_md, "Mirror * Drive", "Mirror", "CMS",    "CMS D1 vs CMS D2"),
    _get_row(ph_md, "Mirror * Drive", "Mirror", "Mirror", "Mirror D1 vs Mirror D2"),
    _get_row(ph_dm, "Drive * Mirror", "Drive",  "D1",     "CMS D1 vs Mirror D1"),
    _get_row(ph_dm, "Drive * Mirror", "Drive",  "D2",     "CMS D2 vs Mirror D2"),
]
ph_df = pd.DataFrame(ph_rows)

fig4, axes4 = plt.subplots(3, 1, figsize=(13, 7),
                            gridspec_kw={"height_ratios": [1.2, 1.0, 1.1]})
fig4.suptitle(
    "2x2 Repeated-Measures ANOVA — mirror glance rate  (REVERSING section)\n"
    f"Gap-fill ≤ {GAP_FILL_MS} ms  |  Glance threshold ≥ {MIN_GAZE_MS} ms  |  DV: glances/min  |  TP1–10, within-subjects",
    fontsize=13, y=0.98
)


def _style_table(tbl, df_ref=None, sig_cols=None, last_row_shade=False):
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.2)
    n_rows = len(df_ref) if df_ref is not None else 0
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#eeeeee"); cell.set_text_props(fontweight="bold")
        elif df_ref is not None and r > 0:
            if sig_cols and c in sig_cols:
                val = df_ref.values[r - 1][c] if r - 1 < len(df_ref) else ""
                if isinstance(val, str) and "*" in val:
                    cell.set_facecolor("#e8f5e9")
            if last_row_shade and r >= n_rows - 1:
                cell.set_facecolor("#f5f5f5")


sh_df = pd.DataFrame(shapiro_rows)
ax = axes4[0]; ax.axis("off")
ax.set_title("Shapiro-Wilk normality test",
             fontsize=10, loc="center", pad=6)
tbl = ax.table(
    cellText=sh_df[["Condition", "n", "W", "p"]].values,
    colLabels=["Condition", "n", "W", "p"],
    cellLoc="center", loc="upper center",
    colWidths=[0.12, 0.06, 0.12, 0.12],
)
_style_table(tbl, sh_df)
for (r, c), cell in tbl.get_celld().items():
    if r > 0 and sh_df.iloc[r - 1]["Normal?"] == "NO":
        cell.set_facecolor("#fff3e0")

ax = axes4[1]; ax.axis("off")
ax.set_title("2x2 rm-ANOVA  (Greenhouse-Geisser corrected)",
             fontsize=10, loc="center", pad=6)
tbl2 = ax.table(
    cellText=aov_d.values, colLabels=aov_d.columns.tolist(),
    cellLoc="center", loc="upper center",
    colWidths=[0.14, 0.06, 0.06, 0.08, 0.12, 0.08, 0.07],
)
_style_table(tbl2, aov_d, sig_cols=[4])

ax = axes4[2]; ax.axis("off")
ax.set_title("Pairwise comparisons (Holm-corrected)",
             fontsize=10, loc="center", pad=6)
tbl3 = ax.table(
    cellText=ph_df.values, colLabels=ph_df.columns.tolist(),
    cellLoc="center", loc="upper center",
    colWidths=[0.17, 0.09, 0.08, 0.11, 0.11, 0.11],
)
_style_table(tbl3, ph_df, sig_cols=[3, 4])

plt.tight_layout(rect=[0, 0, 1, 0.94])
fig4.subplots_adjust(hspace=0.35)
out4 = os.path.join(out_dir, "anova_results_rate_rev.png")
fig4.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out4}")
