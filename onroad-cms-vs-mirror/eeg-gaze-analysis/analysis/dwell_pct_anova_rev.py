"""
Dwell time % rmANOVA -- Reversing section.

DV  : Total mirror dwell time % (sum of all mirror AOIs, gap-fill <= 75 ms,
      glance threshold >= 100 ms) as % of reversing section duration.
Design : 2x2 rm-ANOVA (Mirror x Drive), fully within-subjects, n=10 TPs.

Outputs (saved to All TPs (100ms)/Reversing/):
  combined_boxplot_dwell_rev.png   -- group-level boxplot + ANOVA brackets
  anova_results_dwell_rev.png      -- Shapiro-Wilk + rm-ANOVA + pairwise table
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

# -- Paths ---------------------------------------------------------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_MS      = 100
GAP_MS      = 75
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
X_POS     = [1.0, 1.6, 2.6, 3.2]


# -- Helpers -------------------------------------------------------------------

def section_mask(df, start_marker, end_marker):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains(start_marker, na=False)]
    e  = df[em.str.contains(end_marker,   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(False, index=df.index)
    return ((df["Timestamp"] >= s["Timestamp"].iloc[0]) &
            (df["Timestamp"] <= e["Timestamp"].iloc[0]))


def fill_gaps(aoi_vals, ts_vals, max_gap=GAP_MS):
    vals = np.array(aoi_vals, dtype=object)
    ts   = np.asarray(ts_vals, dtype=float)
    n    = len(vals); i = 0
    while i < n:
        if pd.isna(vals[i]) or str(vals[i]).strip().lower() in ("no aoi", ""):
            j = i + 1
            while j < n and (pd.isna(vals[j]) or
                             str(vals[j]).strip().lower() in ("no aoi", "")):
                j += 1
            gap_dur = ts[min(j, n-1)] - ts[i]
            prev_v  = str(vals[i-1]).strip() if i > 0 else ""
            next_v  = str(vals[j]).strip()   if j < n else ""
            if gap_dur <= max_gap and prev_v == next_v and prev_v in MIRROR_VALS:
                vals[i:j] = prev_v
            i = j
        else:
            i += 1
    return vals


def mirror_dwell_ms(filled_aoi, ts_vals):
    """Sum of mirror glance durations >= MIN_MS after gap fill."""
    vals = np.asarray(filled_aoi, dtype=object)
    ts   = np.asarray(ts_vals, dtype=float)
    n    = len(vals)
    if n < 2:
        return 0.0
    chg    = np.empty(n, bool); chg[0] = True
    for k in range(1, n):
        chg[k] = str(vals[k]).strip() != str(vals[k-1]).strip()
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:]-1, [n-1]])
    total  = 0.0
    for f, l in zip(fi, li):
        lbl = str(vals[f]).strip()
        if lbl not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= MIN_MS:
            total += dur
    return total


# -- Compute total mirror dwell % per TP x condition --------------------------

dwell_pct = {}   # (tp, cond, drv) -> float (%)

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            dwell_pct[(tp, cond, drv)] = np.nan
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = section_mask(df, "START_REVERSE", "END_REVERSE")
        if not mask.any():
            dwell_pct[(tp, cond, drv)] = np.nan
            continue
        df_s     = df.loc[mask].reset_index(drop=True)
        raw      = df_s[AOI_COL].values
        ts       = df_s["Timestamp"].values.astype(float)
        total_ms = ts[-1] - ts[0]
        if total_ms <= 0:
            dwell_pct[(tp, cond, drv)] = np.nan
            continue
        filled  = fill_gaps(raw, ts)
        mir_ms  = mirror_dwell_ms(filled, ts)
        dwell_pct[(tp, cond, drv)] = 100.0 * mir_ms / total_ms


# -- Stat helpers --------------------------------------------------------------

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


def make_boxplot(ax, data_list, colors, alpha=0.55, widths=0.45,
                 show_fliers=False, flier_size=6, positions=None):
    pos_kw = {"positions": positions} if positions is not None else {}
    bp = ax.boxplot(
        data_list, patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1),
        capprops=dict(linewidth=1),
        flierprops=dict(marker="." if show_fliers else "", markersize=flier_size,
                        markeredgewidth=0, alpha=0.4),
        widths=widths, **pos_kw,
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(alpha)
    if show_fliers:
        for flier, col in zip(bp["fliers"], colors):
            flier.set_markerfacecolor(col)
    return bp


# -- ANOVA ---------------------------------------------------------------------

mat = np.array(
    [[dwell_pct[(tp, cond, drv)] for cond, drv in BAR_KEYS]
     for tp in TP_LABELS],
    dtype=float
)

rows = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        v = dwell_pct[(tp, cond, drv)]
        rows.append({"subject": tp, "Mirror": cond, "Drive": f"D{drv}", "dwell_pct": v})
df_long = pd.DataFrame(rows)

aov = pg.rm_anova(
    data=df_long.dropna(subset=["dwell_pct"]),
    dv="dwell_pct", within=["Mirror", "Drive"],
    subject="subject", detailed=True,
)
ph_md = pg.pairwise_tests(
    data=df_long.dropna(subset=["dwell_pct"]),
    dv="dwell_pct", within=["Mirror", "Drive"],
    subject="subject", padjust="holm",
)
ph_dm = pg.pairwise_tests(
    data=df_long.dropna(subset=["dwell_pct"]),
    dv="dwell_pct", within=["Drive", "Mirror"],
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

brackets = [
    (X_POS[0], X_POS[1], 0,   p_cms_drives),
    (X_POS[2], X_POS[3], 0,   p_mir_drives),
    (X_POS[0], X_POS[2], 1.0, p_d1_mirror),
    (X_POS[1], X_POS[3], 1.6, p_d2_mirror),
]

print("\n-- rm-ANOVA on mirror dwell % (reversing section) ------------------")
print(aov[["Source", "ddof1", "ddof2", "F", "p_unc", "p_GG_corr", "ng2"]].to_string(index=False))
print("\n-- Pairwise (Holm) -------------------------------------------------")
for name, p in [
    ("CMS D1 vs CMS D2",       p_cms_drives),
    ("Mirror D1 vs Mirror D2", p_mir_drives),
    ("CMS D1 vs Mirror D1",    p_d1_mirror),
    ("CMS D2 vs Mirror D2",    p_d2_mirror),
]:
    print(f"  {name:<28}  {p_label(p)}")


# ==============================================================================
# FIGURE 1 -- Combined group-level boxplot
# ==============================================================================

fig1, ax1 = plt.subplots(figsize=(9, 8))
fig1.suptitle(
    "Group-level mirror dwell time % -- Reversing section (TP1-10)\n"
    f"Gap-fill <= {GAP_MS} ms  |  Glance threshold >= {MIN_MS} ms  |  each box n=10 participants",
    fontsize=12, y=1.01
)

colors1 = [AOI_COLORS[k] for k in BAR_KEYS]
make_boxplot(ax1, [mat[:, xi] for xi in range(4)], colors1, positions=X_POS)

for xi in range(4):
    valid = mat[:, xi][~np.isnan(mat[:, xi])]
    if len(valid):
        m = np.mean(valid)
        ax1.plot(X_POS[xi], m, "^", color="white",
                 markeredgecolor="black", markeredgewidth=0.9,
                 markersize=7, zorder=6)
        ax1.text(X_POS[xi], m, f"{m:.1f}%",
                 ha="center", va="bottom", fontsize=6.5,
                 color="#222222", zorder=7)

np.random.seed(7)
jit = (np.random.rand(len(TP_LABELS)) - 0.5) * 0.18
for ti, tp in enumerate(TP_LABELS):
    xs = np.array(X_POS) + jit[ti]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        v = dwell_pct[(tp, cond, drv)]
        if not np.isnan(v):
            ax1.scatter(xs[xi], v, color=AOI_COLORS[key], s=40,
                        zorder=4, edgecolors="white", linewidths=0.5)
            ax1.text(xs[xi] + 0.13, v, tp,
                     va="center", fontsize=5.5, color="#555555", zorder=5)

ax1.set_xticks(X_POS)
ax1.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax1.set_ylabel("Mirror dwell time (%)", fontsize=11)
ax1.yaxis.grid(True, alpha=0.25, linestyle="--")
ax1.set_axisbelow(True)
ax1.set_xlim(0.5, 3.8)

ymin = np.nanmin(mat); ymax = np.nanmax(mat); yrange = ymax - ymin
h_tick = yrange * 0.025; h_step = yrange * 0.115
y_base = ymax + yrange * 0.07
ax1.set_ylim(ymin - yrange * 0.04, y_base + 2.3 * h_step)
for x1, x2, level, p in brackets:
    sig_bracket(ax1, x1, x2, y_base + level * h_step, h_tick,
                p_label(p), fontsize=7.5 if (x2 - x1) >= 1.5 else 8.0)

leg1 = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
        for k in BAR_KEYS]
leg1.append(mlines.Line2D([], [], marker="^", color="white", linestyle="None",
                           markeredgecolor="black", markeredgewidth=0.8,
                           markersize=6, label="Mean"))
plt.tight_layout()
fig1.subplots_adjust(bottom=0.18)
fig1.legend(handles=leg1, loc="lower center", ncol=5, fontsize=10,
            frameon=False, title="Condition / marker", title_fontsize=10,
            bbox_to_anchor=(0.5, 0.03))
out1 = os.path.join(out_dir, "combined_boxplot_dwell_rev.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out1}")


# ==============================================================================
# FIGURE 2 -- Statistical results table
# ==============================================================================

# Panel A: Shapiro-Wilk
shapiro_rows = []
for key in BAR_KEYS:
    cond, drv = key
    vals = np.array([dwell_pct[(tp, cond, drv)]
                     for tp in TP_LABELS
                     if pd.notna(dwell_pct[(tp, cond, drv)])])
    W, p = stats.shapiro(vals)
    shapiro_rows.append({
        "Condition": LABELS[key],
        "n":         len(vals),
        "W":         f"{W:.4f}",
        "p":         f"{p:.4f}" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""),
        "Normal?":   "yes" if p > 0.05 else "NO",
        "_p":        p,
    })

# Panel B: ANOVA table
aov_display = aov[["Source", "ddof1", "ddof2", "F", "p_GG_corr", "ng2", "eps"]].copy()
aov_display.columns = ["Source", "df1", "df2", "F", "p (GG-corr)", "ng2", "eps"]
aov_display["F"]           = aov_display["F"].apply(lambda x: f"{x:.3f}")
aov_display["p (GG-corr)"] = aov_display["p (GG-corr)"].apply(
    lambda x: f"{x:.4f}" + (" ***" if x < 0.001 else " **" if x < 0.01 else " *" if x < 0.05 else "")
    if pd.notna(x) else "-")
aov_display["ng2"] = aov_display["ng2"].apply(lambda x: f"{x:.3f}")
aov_display["eps"] = aov_display["eps"].apply(lambda x: f"{x:.3f}")

# Panel C: Pairwise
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

fig2, axes2 = plt.subplots(3, 1, figsize=(13, 7),
                            gridspec_kw={"height_ratios": [1.2, 1.0, 1.1]})
fig2.suptitle(
    "2x2 Repeated-Measures ANOVA -- mirror dwell time % (reversing section)\n"
    f"Gap-fill <= {GAP_MS} ms  |  Glance threshold >= {MIN_MS} ms  |  DV: mirror dwell %  |  TP1-10, within-subjects",
    fontsize=13, y=0.98
)

sh_df = pd.DataFrame(shapiro_rows)

# Panel A
ax = axes2[0]; ax.axis("off")
ax.set_title("Shapiro-Wilk normality test",
             fontsize=10, loc="center", pad=6)
tbl = ax.table(
    cellText=sh_df[["Condition", "n", "W", "p"]].values,
    colLabels=["Condition", "n", "W", "p"],
    cellLoc="center", loc="upper center",
    colWidths=[0.12, 0.06, 0.12, 0.12],
)
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.2)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#eeeeee"); cell.set_text_props(fontweight="bold")
    elif r > 0 and sh_df.iloc[r - 1]["Normal?"] == "NO":
        cell.set_facecolor("#fff3e0")

# Panel B
ax = axes2[1]; ax.axis("off")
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
ax = axes2[2]; ax.axis("off")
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
fig2.subplots_adjust(hspace=0.35)
out2 = os.path.join(out_dir, "anova_results_dwell_rev.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
