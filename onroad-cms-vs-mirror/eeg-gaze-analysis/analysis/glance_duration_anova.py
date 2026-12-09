"""
Glance duration — boxplots + 2×2 repeated-measures ANOVA.

Outputs (saved to All TPs/ANOVA/):
  1. per_tp_boxplots.png       — 2×5 grid, one subplot per TP,
                                 4 boxes per subplot (CMS D1/D2, Mirror D1/D2)
                                 of individual glance durations.
  2. combined_boxplot.png      — per-participant medians (n=10 per box),
                                 raw left panel / log-transformed right panel,
                                 TP dots connected across conditions.
  3. anova_results.png         — table of 2×2 rm-ANOVA results (log-transformed
                                 medians) + Shapiro test on residuals.

Statistical pipeline:
  - DV  : median mirror glance duration per participant × condition × drive
  - Unit : TP (n=10), fully within-subjects
  - Transform : log10(median_ms) checked for normality of residuals
  - Test : pingouin.rm_anova — 2-way (Mirror × Drive), both within-subjects
  - Post-hoc : pairwise_tests (Bonferroni) if any factor p < 0.05
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines   as mlines
from scipy  import stats
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- Paths -----------------------------------------------------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs", "ANOVA")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 100
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
Y_CAP_MS    = 1500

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


# -- Helpers ---------------------------------------------------------------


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


# -- Collect individual glances + compute per-TP medians -------------------

# indiv[(tp, cond, drv)] = list of durations
# median_ms[(tp, cond, drv)] = float
indiv     = {}
median_ms = {}

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            indiv[(tp, cond, drv)]     = []
            median_ms[(tp, cond, drv)] = np.nan
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = drive_section_mask(df)
        df_d = df.loc[mask].reset_index(drop=True)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        durs = get_durations(aoi_filled, df_d["Timestamp"].values)
        indiv[(tp, cond, drv)]     = durs
        median_ms[(tp, cond, drv)] = np.median(durs) if durs else np.nan

# -- Build long-format df for ANOVA ----------------------------------------

rows = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        med = median_ms[(tp, cond, drv)]
        rows.append({
            "subject": tp,
            "Mirror":  cond,
            "Drive":   f"D{drv}",
            "median_ms":     med,
            "log_median_ms": np.log10(med) if (med > 0 and not np.isnan(med)) else np.nan,
        })
df_long = pd.DataFrame(rows)
print("\n-- Per-participant medians (ms) ------------------")
pivot = df_long.pivot_table(index="subject",
                             columns=["Mirror", "Drive"],
                             values="median_ms")
print(pivot.to_string())


# ==========================================================================
# FIGURE 1 — Per-TP boxplots (individual glances, 2×5 grid)
# ==========================================================================

fig1, axes = plt.subplots(2, 5, figsize=(22, 8), sharey=True)
fig1.suptitle(
    "Mirror glance duration per participant — individual glances\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  y-axis capped at {Y_CAP_MS} ms",
    fontsize=13, y=1.01
)

for idx, tp in enumerate(TP_LABELS):
    ax  = axes[idx // 5][idx % 5]
    data_boxes = []
    colors     = []
    labels_tp  = []

    for key in BAR_KEYS:
        cond, drv = key
        d = indiv[(tp, cond, drv)]
        data_boxes.append(d if d else [np.nan])
        colors.append(AOI_COLORS[key])
        labels_tp.append(LABELS[key])

    bp = ax.boxplot(data_boxes, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5),
                    whiskerprops=dict(linewidth=0.8),
                    capprops=dict(linewidth=0.8),
                    flierprops=dict(marker=".", markersize=2,
                                   markeredgewidth=0, alpha=0.3),
                    widths=0.55)

    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for flier, col in zip(bp["fliers"], colors):
        flier.set_markerfacecolor(col)

    # Overlay median (diamond) and mean (triangle) markers
    for xi, key in enumerate(BAR_KEYS, start=1):
        cond, drv = key
        d = indiv[(tp, cond, drv)]
        med = median_ms[(tp, cond, drv)]
        if not np.isnan(med):
            ax.plot(xi, med, "D", color="black", markersize=4, zorder=5)
        if d:
            ax.plot(xi, np.mean(d), "^", color="white",
                    markeredgecolor="black", markeredgewidth=0.8,
                    markersize=5, zorder=6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.set_ylim(0, Y_CAP_MS)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Duration (ms)", fontsize=9)

legend_handles = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
                  for k in BAR_KEYS]
legend_handles += [
    mlines.Line2D([], [], marker="D", color="black", linestyle="None",
                  markersize=5, label="Median"),
    mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                  markeredgecolor="black", markeredgewidth=0.8,
                  markersize=6, label="Mean"),
]
fig1.legend(handles=legend_handles, loc="lower center", ncol=6,
            fontsize=9, framealpha=0.9, title="Condition / marker",
            title_fontsize=9, bbox_to_anchor=(0.5, -0.03))

plt.tight_layout()
out1 = os.path.join(out_dir, "per_tp_boxplots.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")


# ==========================================================================
# STATISTICS (computed early — needed for significance brackets in Fig 2)
# ==========================================================================

shapiro_rows = []
for key in BAR_KEYS:
    cond, drv = key
    vals = df_long.loc[(df_long.Mirror == cond) &
                       (df_long.Drive  == f"D{drv}"), "log_median_ms"].dropna().values
    W, p = stats.shapiro(vals)
    shapiro_rows.append({"Condition": LABELS[key], "n": len(vals),
                         "W": W, "p": p,
                         "Normal (p>0.05)": "yes" if p > 0.05 else "NO"})

aov = pg.rm_anova(data=df_long.dropna(subset=["log_median_ms"]),
                  dv="log_median_ms",
                  within=["Mirror", "Drive"],
                  subject="subject",
                  detailed=True)

ph = pg.pairwise_tests(data=df_long.dropna(subset=["log_median_ms"]),
                       dv="log_median_ms",
                       within=["Mirror", "Drive"],
                       subject="subject",
                       padjust="holm")

# Pingouin sets p_corr=NaN for single-comparison groups (Holm family of 1
# needs no correction, so p_corr = p_unc × 1 = p_unc).  Fill those NaNs.
ph["p_corr"] = ph["p_corr"].fillna(ph["p_unc"])

# Extract key p-values for brackets (always use p_corr — consistent)
p_mirror      = ph.loc[ph["Contrast"] == "Mirror",        "p_corr"].values[0]
p_drive       = ph.loc[ph["Contrast"] == "Drive",         "p_corr"].values[0]
p_interaction = aov.loc[aov["Source"] == "Mirror * Drive","p_unc"].values[0]
p_cms_drives  = ph.loc[(ph["Contrast"] == "Mirror * Drive") &
                        (ph["Mirror"]   == "CMS"),    "p_corr"].values[0]
p_mir_drives  = ph.loc[(ph["Contrast"] == "Mirror * Drive") &
                        (ph["Mirror"]   == "Mirror"), "p_corr"].values[0]


def p_label(p):
    """Short significance string for bracket annotation."""
    if pd.isna(p):
        return "n.s."
    if p < 0.001: return f"p<0.001 ***"
    if p < 0.01:  return f"p={p:.3f} **"
    if p < 0.05:  return f"p={p:.3f} *"
    return "n.s."


def sig_bracket(ax, x1, x2, y, h, label, fontsize=8):
    """Draw a horizontal significance bracket from x1 to x2."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=1.1, color="black", clip_on=False, zorder=8)
    is_sig = any(s in label for s in ["*", "**", "***"])
    ax.text((x1 + x2) / 2, y + h * 1.15, label,
            ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold" if is_sig else "normal",
            color="black" if is_sig else "#777777", zorder=8)


# ==========================================================================
# FIGURE 2 — Combined: per-participant medians, raw + log, TP dots
# ==========================================================================

fig2, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle(
    "Per-participant median glance duration — TP1–10\n"
    "Unit of analysis for 2×2 rm-ANOVA  (each dot = one participant)",
    fontsize=12, y=1.01
)

np.random.seed(7)
stored_mats = {}   # col_name -> (ax, mat) — used for bracket placement

for ax, col_name, ylabel, title_sfx in [
    (ax_raw, "median_ms",     "Glance duration (ms)", "Raw"),
    (ax_log, "log_median_ms", "Glance duration (ms)", "Log\u2081\u2080-transformed"),
]:
    # Build matrix: rows=TPs, cols=4 conditions
    mat = np.array([
        [df_long.loc[(df_long.subject == tp) &
                     (df_long.Mirror  == cond) &
                     (df_long.Drive   == f"D{drv}"), col_name].values[0]
         for cond, drv in BAR_KEYS]
        for tp in TP_LABELS
    ])   # shape (10, 4)

    # Boxplot of the 10 per-TP values per condition
    bp = ax.boxplot(
        [mat[:, xi] for xi in range(4)],
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1),
        capprops=dict(linewidth=1),
        flierprops=dict(marker="", markersize=0),   # hide — we draw dots instead
        widths=0.45,
    )
    for patch, key in zip(bp["boxes"], BAR_KEYS):
        patch.set_facecolor(AOI_COLORS[key])
        patch.set_alpha(0.55)

    # Mean markers (white triangle) per condition
    for xi in range(4):
        col_vals = mat[:, xi]
        valid = col_vals[~np.isnan(col_vals)]
        if len(valid) > 0:
            ax.plot(xi + 1, np.mean(valid), "^", color="white",
                    markeredgecolor="black", markeredgewidth=0.9,
                    markersize=7, zorder=6)

    # Per-TP dots (no connecting lines)
    jit = (np.random.rand(len(TP_LABELS)) - 0.5) * 0.18
    for ti, tp in enumerate(TP_LABELS):
        xs = np.arange(1, 5) + jit[ti]
        ys = mat[ti]
        valid = ~np.isnan(ys)
        for xi, (x, y, key) in enumerate(zip(xs, ys, BAR_KEYS)):
            if not np.isnan(y):
                ax.scatter(x, y, color=AOI_COLORS[key], s=40,
                           zorder=4, edgecolors="white", linewidths=0.5)
                ax.text(x + 0.13, y, tp,
                        va="center", fontsize=5.5, color="#555555", zorder=5)

    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title_sfx, fontsize=11)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_xlim(0.3, 5.2)
    stored_mats[col_name] = (ax, mat)

# -- Significance brackets -------------------------------------------------
for col_name, (ax, mat) in stored_mats.items():
    ymax   = np.nanmax(mat)
    ymin   = np.nanmin(mat)
    yrange = ymax - ymin

    # Extra room at top for brackets (35% of data range)
    ax.set_ylim(ymin - yrange * 0.08, ymax + yrange * 0.42)

    h       = yrange * 0.028   # tick height on bracket
    y_inner = ymax + yrange * 0.08   # D1<->D2 brackets
    y_outer = ymax + yrange * 0.22   # CMS<->Mirror bracket

    # Drive effect within CMS: D1 (x=1) <-> D2 (x=2)
    sig_bracket(ax, 1, 2, y_inner, h, p_label(p_cms_drives), fontsize=7.5)
    # Drive effect within Mirror: D1 (x=3) <-> D2 (x=4)
    sig_bracket(ax, 3, 4, y_inner, h, p_label(p_mir_drives), fontsize=7.5)
    # Mirror main effect: CMS block <-> Mirror block
    sig_bracket(ax, 1.5, 3.5, y_outer, h, p_label(p_mirror), fontsize=8.5)

plt.tight_layout()
out2 = os.path.join(out_dir, "combined_boxplot.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")


# ==========================================================================
# STATISTICS — print results (objects already computed above)
# ==========================================================================

print("\n-- Shapiro-Wilk on log10(median) per condition ------------------")
for row in shapiro_rows:
    print(f"  {row['Condition']}: W={row['W']:.4f}, p={row['p']:.4f}  "
          f"({'normal' if row['p']>0.05 else 'NOT normal'})")

print("\n-- 2×2 rm-ANOVA (DV = log10 median duration) --------------------")
print(aov[["Source", "ddof1", "ddof2", "F", "p_unc",
           "p_GG_corr", "ng2", "eps"]].to_string(index=False))

print("\n-- Post-hoc pairwise (Holm-corrected, NaN filled with p_unc) ----")
print(ph[["Contrast", "Mirror", "A", "B",
          "T", "dof", "p_unc", "p_corr", "hedges"]].to_string(index=False))


# ==========================================================================
# FIGURE 3 — ANOVA results table as figure
# ==========================================================================

fig3, axes3 = plt.subplots(3, 1, figsize=(13, 10))
fig3.suptitle(
    "2×2 Repeated-Measures ANOVA — mirror glance duration\n"
    "DV: log\u2081\u2080(median ms per participant)  |  TP1–10, within-subjects",
    fontsize=13, y=1.01
)

# -- Panel A: Shapiro table ------------------------------------------------
ax = axes3[0]
ax.axis("off")
ax.set_title("Shapiro-Wilk normality test  (log\u2081\u2080 median per condition, n=10)",
             fontsize=10, loc="left", pad=4)
sh_df = pd.DataFrame(shapiro_rows)
tbl = ax.table(
    cellText=sh_df[["Condition", "n", "W", "p", "Normal (p>0.05)"]].values,
    colLabels=["Condition", "n", "W", "p", "Normal?"],
    cellLoc="center", loc="center",
    colWidths=[0.22, 0.08, 0.18, 0.18, 0.18],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.5)
tbl.scale(1, 1.55)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee")
        cell.set_text_props(fontweight="bold")
    elif sh_df.iloc[r - 1]["Normal (p>0.05)"] == "NO":
        cell.set_facecolor("#fff3e0")

# -- Panel B: ANOVA table --------------------------------------------------
ax = axes3[1]
ax.axis("off")
ax.set_title("2×2 rm-ANOVA  (Greenhouse-Geisser corrected)",
             fontsize=10, loc="left", pad=4)

aov_display = aov[["Source", "ddof1", "ddof2", "F", "p_unc", "p_GG_corr", "ng2", "eps"]].copy()
aov_display.columns = ["Source", "df1", "df2", "F", "p (uncorr)", "p (GG-corr)", "ng2", "eps"]
aov_display["F"]          = aov_display["F"].apply(lambda x: f"{x:.3f}")
aov_display["p (uncorr)"] = aov_display["p (uncorr)"].apply(
    lambda x: f"{x:.4f}" + (" *" if x < 0.05 else ""))
aov_display["p (GG-corr)"]= aov_display["p (GG-corr)"].apply(
    lambda x: f"{x:.4f}" + (" *" if x < 0.05 else "") if pd.notna(x) else "—")
aov_display["ng2"]        = aov_display["ng2"].apply(lambda x: f"{x:.3f}")
aov_display["eps"]        = aov_display["eps"].apply(lambda x: f"{x:.3f}")

tbl2 = ax.table(
    cellText=aov_display.values,
    colLabels=aov_display.columns.tolist(),
    cellLoc="center", loc="center",
    colWidths=[0.24, 0.07, 0.07, 0.10, 0.12, 0.12, 0.09, 0.08],
)
tbl2.auto_set_font_size(False)
tbl2.set_fontsize(9.5)
tbl2.scale(1, 1.55)
for (r, c), cell in tbl2.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee")
        cell.set_text_props(fontweight="bold")
    elif r > 0 and c in [4, 5]:   # p-value columns
        val = aov_display.values[r - 1][c]
        if isinstance(val, str) and "*" in val:
            cell.set_facecolor("#e8f5e9")

# -- Panel C: Post-hoc table -----------------------------------------------
ax = axes3[2]
ax.axis("off")
ax.set_title("Post-hoc pairwise comparisons (Holm corrected)",
             fontsize=10, loc="left", pad=4)

ph_display = ph[["Contrast", "Mirror", "A", "B",
                  "T", "dof", "p_unc", "p_corr", "hedges"]].copy()
ph_display["T"]      = ph_display["T"].apply(lambda x: f"{x:.3f}")
ph_display["p_unc"]  = ph_display["p_unc"].apply(
    lambda x: f"{x:.4f}" + (" *" if x < 0.05 else ""))
ph_display["p_corr"] = ph_display["p_corr"].apply(
    lambda x: f"{x:.4f}" + (" *" if pd.notna(x) and x < 0.05 else "")
    if pd.notna(x) else "—")
ph_display["hedges"] = ph_display["hedges"].apply(lambda x: f"{x:.3f}")
ph_display.columns   = ["Contrast", "Condition", "A", "B",
                         "T", "dof", "p (uncorr)", "p (Holm)", "Hedges g"]

tbl3 = ax.table(
    cellText=ph_display.values,
    colLabels=ph_display.columns.tolist(),
    cellLoc="center", loc="center",
    colWidths=[0.20, 0.14, 0.10, 0.10, 0.10, 0.07, 0.12, 0.11, 0.10],
)
tbl3.auto_set_font_size(False)
tbl3.set_fontsize(8.5)
tbl3.scale(1, 1.5)
for (r, c), cell in tbl3.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee")
        cell.set_text_props(fontweight="bold")
    elif r > 0 and c in [6, 7]:
        val = ph_display.values[r - 1][c]
        if isinstance(val, str) and "*" in val:
            cell.set_facecolor("#e8f5e9")

plt.tight_layout()
out3 = os.path.join(out_dir, "anova_results.png")
fig3.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out3}")
print(f"\nAll outputs in: {out_dir}")
