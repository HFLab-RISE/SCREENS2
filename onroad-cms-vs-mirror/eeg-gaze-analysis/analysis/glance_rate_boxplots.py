"""
Glance rate (glances/min) — per-TP bar charts + group-level boxplot + stats table.

Outputs (saved to All TPs/Bar Charts/):
  per_tp_barcharts_rate.png   — 2x5 grid, one subplot per TP (TP1-TP10),
                                4 bars = glance rate per condition.
  combined_boxplot_rate.png   — group-level boxplot (n=10 per box),
                                TP dots overlaid, ANOVA significance brackets.
  anova_results_rate.png      — Shapiro-Wilk + rm-ANOVA + pairwise table.

Statistical pipeline:
  DV      : log10(glance rate) per participant x condition x drive
  Design  : 2x2 rm-ANOVA (Mirror x Drive), fully within-subjects
  Post-hoc: pg.pairwise_tests, Holm-corrected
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
X_POS     = [1.0, 1.6, 2.6, 3.2]   # grouped: CMS{D1,D2} | Mirror{D1,D2}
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


def drive_duration_min(df):
    """Drive duration in minutes derived from START/END_DRIVE markers."""
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 1000.0 / 60.0


def count_mirror_glances(aoi_vals, timestamps):
    """Count discrete mirror glances >= MIN_GAZE_MS."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    count  = 0
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        if ts[l] - ts[f] >= MIN_GAZE_MS:
            count += 1
    return count


# ── Collect glance rates per TP ───────────────────────────────────────────

rate = {}   # (tp, cond, drv) -> glances/min

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            rate[(tp, cond, drv)] = np.nan
            continue
        df      = pd.read_csv(fpath, low_memory=False)
        dur_min = drive_duration_min(df)
        mask    = drive_section_mask(df)
        df_d    = df.loc[mask].reset_index(drop=True)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        n       = count_mirror_glances(aoi_filled, df_d["Timestamp"].values)
        rate[(tp, cond, drv)] = n / dur_min if dur_min > 0 else np.nan


# ── Helpers (stat + bracket) ──────────────────────────────────────────────

def p_label(p):
    if pd.isna(p):   return "n.s."
    if p < 0.001:    return "p<0.001 ***"
    if p < 0.01:     return f"p={p:.3f} **"
    if p < 0.05:     return f"p={p:.3f} *"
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


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Per-TP bar charts (one rate value per condition per TP)
# ══════════════════════════════════════════════════════════════════════════

fig1, axes = plt.subplots(2, 5, figsize=(22, 8), sharey=True)
fig1.suptitle(
    "Mirror glance rate per participant (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=13, y=1.01
)

x_pos     = np.arange(len(BAR_KEYS))
bar_width = 0.6

for idx, tp in enumerate(TP_LABELS):
    ax      = axes[idx // 5][idx % 5]
    heights = np.array([rate[(tp, cond, drv)] for cond, drv in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]

    ax.bar(x_pos, heights, width=bar_width, color=colors, alpha=0.85,
           edgecolor="white", linewidth=0.6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance rate (glances/min)", fontsize=9)

plt.tight_layout()

# Value labels after layout is finalised
all_rates    = [v for v in rate.values() if not np.isnan(v)]
label_offset = (max(all_rates) * 0.015) if all_rates else 0.1

for idx, tp in enumerate(TP_LABELS):
    ax = axes[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = rate[(tp, cond, drv)]
        if not np.isnan(h):
            ax.text(xi, h + label_offset, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.5, color="#333333")

legend_handles = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
                  for k in BAR_KEYS]
fig1.subplots_adjust(bottom=0.15)
fig1.legend(handles=legend_handles, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, -0.01))

out1 = os.path.join(out_dir, "per_tp_barcharts_rate.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")


# ══════════════════════════════════════════════════════════════════════════
# ANOVA — log10(rate) on per-TP rates (run before Figure 2)
# ══════════════════════════════════════════════════════════════════════════

# Matrix shape (10, 4): rows=TPs, cols=4 conditions
mat = np.array([
    [rate[(tp, cond, drv)] for cond, drv in BAR_KEYS]
    for tp in TP_LABELS
], dtype=float)

rows = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        v = rate[(tp, cond, drv)]
        rows.append({
            "subject":    tp,
            "Mirror":     cond,
            "Drive":      f"D{drv}",
            "rate":       v,
        })
df_long = pd.DataFrame(rows)

aov = pg.rm_anova(
    data=df_long.dropna(subset=["rate"]),
    dv="rate",
    within=["Mirror", "Drive"],
    subject="subject",
    detailed=True,
)
ph_md = pg.pairwise_tests(
    data=df_long.dropna(subset=["rate"]),
    dv="rate",
    within=["Mirror", "Drive"],
    subject="subject",
    padjust="holm",
)
ph_dm = pg.pairwise_tests(
    data=df_long.dropna(subset=["rate"]),
    dv="rate",
    within=["Drive", "Mirror"],
    subject="subject",
    padjust="holm",
)


def _ph_p(df_ph, contrast, col, level):
    sel = df_ph[(df_ph["Contrast"] == contrast) & (df_ph[col] == level)]
    if len(sel) == 0:
        return np.nan
    pval = sel["p_corr"].values[0] if "p_corr" in sel.columns else np.nan
    if pd.isna(pval):
        pval = sel["p_unc"].values[0]
    return pval


p_cms_drives  = _ph_p(ph_md, "Mirror * Drive", "Mirror", "CMS")
p_mir_drives  = _ph_p(ph_md, "Mirror * Drive", "Mirror", "Mirror")
p_d1_mirror   = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D1")
p_d2_mirror   = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D2")
brackets = [
    (X_POS[0], X_POS[1], 0,   p_cms_drives),  # CMS D1 vs CMS D2
    (X_POS[2], X_POS[3], 0,   p_mir_drives),  # Mirror D1 vs Mirror D2
    (X_POS[0], X_POS[2], 1.0, p_d1_mirror),   # CMS D1 vs Mirror D1
    (X_POS[1], X_POS[3], 1.6, p_d2_mirror),   # CMS D2 vs Mirror D2 (staggered)
]

print("\n-- rm-ANOVA on raw rate (glances/min) --")
print(aov[["Source", "ddof1", "ddof2", "F", "p_unc", "p_GG_corr", "ng2"]].to_string(index=False))
print("\n-- Pairwise (Holm, from pingouin) --")
for name, p in [
    ("CMS D1 vs CMS D2",       p_cms_drives),
    ("Mirror D1 vs Mirror D2", p_mir_drives),
    ("CMS D1 vs Mirror D1",    p_d1_mirror),
    ("CMS D2 vs Mirror D2",    p_d2_mirror),
]:
    print(f"  {name:<28}  {p_label(p)}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Combined group-level boxplot with ANOVA brackets
# ══════════════════════════════════════════════════════════════════════════

fig2, ax2 = plt.subplots(figsize=(9, 8))
fig2.suptitle(
    "Group-level mirror glance rate (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  each box n=10 participants",
    fontsize=12, y=1.01
)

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


colors2 = [AOI_COLORS[k] for k in BAR_KEYS]
make_boxplot(ax2, [mat[:, xi] for xi in range(4)], colors2, positions=X_POS)

# Mean triangles
for xi in range(4):
    valid = mat[:, xi][~np.isnan(mat[:, xi])]
    if len(valid):
        m = np.mean(valid)
        ax2.plot(X_POS[xi], m, "^", color="white",
                 markeredgecolor="black", markeredgewidth=0.9,
                 markersize=7, zorder=6)
        ax2.text(X_POS[xi], m, f"{m:.1f}",
                 ha="center", va="bottom", fontsize=6.5,
                 color="#222222", zorder=7)

# TP dots — same jitter per participant across conditions
np.random.seed(7)
jit = (np.random.rand(len(TP_LABELS)) - 0.5) * 0.18
for ti, tp in enumerate(TP_LABELS):
    xs = np.array(X_POS) + jit[ti]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        v = rate[(tp, cond, drv)]
        if not np.isnan(v):
            ax2.scatter(xs[xi], v, color=AOI_COLORS[key], s=40,
                        zorder=4, edgecolors="white", linewidths=0.5)
            ax2.text(xs[xi] + 0.13, v, tp,
                     va="center", fontsize=5.5, color="#555555", zorder=5)

ax2.set_xticks(X_POS)
ax2.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax2.set_ylabel("Glance rate (glances/min)", fontsize=11)
ax2.yaxis.grid(True, alpha=0.25, linestyle="--")
ax2.set_axisbelow(True)
ax2.set_xlim(0.5, 3.8)

# Significance brackets
ymin   = np.nanmin(mat)
ymax   = np.nanmax(mat)
yrange = ymax - ymin
h_tick = yrange * 0.025
h_step = yrange * 0.115
y_base = ymax + yrange * 0.07
ax2.set_ylim(ymin - yrange * 0.04, y_base + 2.3 * h_step)  # room for 2 bracket levels

for x1, x2, level, p in brackets:
    y  = y_base + level * h_step
    fs = 7.5 if (x2 - x1) >= 1.5 else 8.0
    sig_bracket(ax2, x1, x2, y, h_tick, p_label(p), fontsize=fs)

legend_handles2 = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
                   for k in BAR_KEYS]
legend_handles2.append(
    mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                  markeredgecolor="black", markeredgewidth=0.8,
                  markersize=6, label="Mean")
)
plt.tight_layout()
fig2.subplots_adjust(bottom=0.18)
fig2.legend(handles=legend_handles2, loc="lower center", ncol=5,
            fontsize=10, frameon=False, title="Condition / marker",
            title_fontsize=10, bbox_to_anchor=(0.5, 0.03))

out2 = os.path.join(out_dir, "combined_boxplot_rate.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2b — Outlier-dot variant (no per-TP labels)
# ══════════════════════════════════════════════════════════════════════════

fig2b, ax2b = plt.subplots(figsize=(9, 8))
fig2b.suptitle(
    "Group-level mirror glance rate (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  each box n=10 participants",
    fontsize=12, y=1.01
)

make_boxplot(ax2b, [mat[:, xi] for xi in range(4)], colors2, show_fliers=True, flier_size=14, positions=X_POS)

for xi in range(4):
    valid = mat[:, xi][~np.isnan(mat[:, xi])]
    if len(valid):
        m = np.mean(valid)
        ax2b.plot(X_POS[xi], m, "^", color="white",
                  markeredgecolor="black", markeredgewidth=0.9,
                  markersize=7, zorder=6)
        ax2b.text(X_POS[xi], m, f"{m:.1f}",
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
            ax2b.text(X_POS[xi] + 0.08, v, tp,
                      va='center', fontsize=5.5, color='#555555', zorder=7)

ax2b.set_xticks(X_POS)
ax2b.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax2b.set_ylabel("Glance rate (glances/min)", fontsize=11)
ax2b.yaxis.grid(True, alpha=0.25, linestyle="--")
ax2b.set_axisbelow(True)
ax2b.set_xlim(0.5, 3.8)

ymin2b = np.nanmin(mat); ymax2b = np.nanmax(mat); yrange2b = ymax2b - ymin2b
h_tick2b = yrange2b * 0.025; h_step2b = yrange2b * 0.115
y_base2b  = ymax2b + yrange2b * 0.07
ax2b.set_ylim(ymin2b - yrange2b * 0.04, y_base2b + 2.3 * h_step2b)
for x1, x2, level, p in brackets:
    sig_bracket(ax2b, x1, x2, y_base2b + level * h_step2b, h_tick2b,
                p_label(p), fontsize=7.5 if (x2 - x1) >= 1.5 else 8.0)

legend_handles2b = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
                    for k in BAR_KEYS]
legend_handles2b.append(
    mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                  markeredgecolor="black", markeredgewidth=0.8,
                  markersize=6, label="Mean")
)
plt.tight_layout()
fig2b.subplots_adjust(bottom=0.18)
fig2b.legend(handles=legend_handles2b, loc="lower center", ncol=5,
             fontsize=10, frameon=False, title="Condition / marker",
             title_fontsize=10, bbox_to_anchor=(0.5, 0.03))
out2b = os.path.join(out_dir, "combined_boxplot_rate_outliers.png")
fig2b.savefig(out2b, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2b}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Statistical results table
# ══════════════════════════════════════════════════════════════════════════

# Panel A: Shapiro-Wilk on log10(rate) per condition
shapiro_rows = []
for key in BAR_KEYS:
    cond, drv = key
    vals = np.array([
        rate[(tp, cond, drv)]
        for tp in TP_LABELS
        if pd.notna(rate[(tp, cond, drv)])
    ])
    W, p = stats.shapiro(vals)
    shapiro_rows.append({
        "Condition": LABELS[key],
        "n": len(vals),
        "W": f"{W:.4f}",
        "p": f"{p:.4f}" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""),
        "Normal?": "yes" if p > 0.05 else "NO",
        "_p": p,
    })

# Panel B: ANOVA table
aov_display = aov[["Source", "ddof1", "ddof2", "F",
                    "p_GG_corr", "ng2", "eps"]].copy()
aov_display.columns = ["Source", "df1", "df2", "F",
                        "p (GG-corr)", "ng\u00b2", "eps"]
aov_display["F"]           = aov_display["F"].apply(lambda x: f"{x:.3f}")
aov_display["p (GG-corr)"] = aov_display["p (GG-corr)"].apply(
    lambda x: f"{x:.4f}" + (" ***" if x < 0.001 else " **" if x < 0.01 else " *" if x < 0.05 else "")
    if pd.notna(x) else "-")
aov_display["ng\u00b2"] = aov_display["ng\u00b2"].apply(lambda x: f"{x:.3f}")
aov_display["eps"]      = aov_display["eps"].apply(lambda x: f"{x:.3f}")

# Panel C: Pairwise summary
def _fmt_p(p):
    if pd.isna(p): return "-"
    return f"{p:.4f}" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else "")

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
        "p (Holm)":   _fmt_p(r["p_corr"]) if pd.notna(r.get("p_corr", np.nan)) else _fmt_p(r["p_unc"]),
        "Hedges g":   f"{r['hedges']:.3f}" if pd.notna(r.get("hedges", np.nan)) else "-",
    }

ph_rows = [
    _get_row(ph_md, "Mirror * Drive", "Mirror", "CMS",    "CMS D1 vs CMS D2"),
    _get_row(ph_md, "Mirror * Drive", "Mirror", "Mirror", "Mirror D1 vs Mirror D2"),
    _get_row(ph_dm, "Drive * Mirror", "Drive",  "D1",     "CMS D1 vs Mirror D1"),
    _get_row(ph_dm, "Drive * Mirror", "Drive",  "D2",     "CMS D2 vs Mirror D2"),
]
ph_df = pd.DataFrame(ph_rows)

fig3, axes3 = plt.subplots(3, 1, figsize=(13, 7),
                            gridspec_kw={"height_ratios": [1.2, 1.0, 1.1]})
fig3.suptitle(
    "2x2 Repeated-Measures ANOVA — mirror glance rate\n"
    f"Gap-fill ≤ {GAP_FILL_MS} ms  |  Glance threshold ≥ {MIN_GAZE_MS} ms  |  DV: glances/min  |  TP1–10, within-subjects",
    fontsize=13, y=0.98
)

# Panel A
ax = axes3[0]
ax.axis("off")
ax.set_title("Shapiro-Wilk normality test",
             fontsize=10, loc="center", pad=6)
sh_df = pd.DataFrame(shapiro_rows)
tbl = ax.table(
    cellText=sh_df[["Condition", "n", "W", "p"]].values,
    colLabels=["Condition", "n", "W", "p"],
    cellLoc="center", loc="upper center",
    colWidths=[0.12, 0.06, 0.13, 0.13],
)
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.2)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee"); cell.set_text_props(fontweight="bold")
    elif r > 0 and sh_df.iloc[r - 1]["Normal?"] == "NO":
        cell.set_facecolor("#fff3e0")

# Panel B
ax = axes3[1]
ax.axis("off")
ax.set_title("2x2 rm-ANOVA  (Greenhouse-Geisser corrected)",
             fontsize=10, loc="center", pad=6)
tbl2 = ax.table(
    cellText=aov_display.values,
    colLabels=aov_display.columns.tolist(),
    cellLoc="center", loc="upper center",
    colWidths=[0.14, 0.06, 0.06, 0.08, 0.12, 0.08, 0.07],
)
tbl2.auto_set_font_size(False); tbl2.set_fontsize(9.5); tbl2.scale(1, 1.2)
for (r, c), cell in tbl2.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee"); cell.set_text_props(fontweight="bold")
    elif r > 0 and c in [4]:
        val = aov_display.values[r - 1][c]
        if isinstance(val, str) and "*" in val:
            cell.set_facecolor("#e8f5e9")

# Panel C
ax = axes3[2]
ax.axis("off")
ax.set_title("Pairwise comparisons (Holm-corrected)",
             fontsize=10, loc="center", pad=6)
tbl3 = ax.table(
    cellText=ph_df.values,
    colLabels=ph_df.columns.tolist(),
    cellLoc="center", loc="upper center",
    colWidths=[0.17, 0.09, 0.08, 0.11, 0.11, 0.11],
)
tbl3.auto_set_font_size(False); tbl3.set_fontsize(9.5); tbl3.scale(1, 1.2)
for (r, c), cell in tbl3.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee"); cell.set_text_props(fontweight="bold")
    elif r > 0 and c in [3, 4]:
        val = ph_df.values[r - 1][c]
        if isinstance(val, str) and "*" in val:
            cell.set_facecolor("#e8f5e9")

plt.tight_layout(rect=[0, 0, 1, 0.94])
fig3.subplots_adjust(hspace=0.35)
out3 = os.path.join(out_dir, "anova_results_rate.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out3}")
