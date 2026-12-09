"""
dwell_pct_barchart_rev.py

Bar chart version of combined_boxplot_dwell_rev.png.
DV: total mirror dwell time % (reversing section).
Shows mean ± 95% CI bars, no individual TP dots.
Significance brackets carried over from the rm-ANOVA.

Output: All TPs (100ms)/Reversing/barchart_dwell_rev.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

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
X_POS     = [1.0, 1.6, 2.5, 3.1]


# ── Data helpers ──────────────────────────────────────────────────────────────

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


# ── Collect dwell % ───────────────────────────────────────────────────────────

dwell_pct = {}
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
        ts       = df_s["Timestamp"].values.astype(float)
        total_ms = ts[-1] - ts[0]
        if total_ms <= 0:
            dwell_pct[(tp, cond, drv)] = np.nan
            continue
        filled = fill_gaps(df_s[AOI_COL].values, ts)
        dwell_pct[(tp, cond, drv)] = 100.0 * mirror_dwell_ms(filled, ts) / total_ms

mat = np.array(
    [[dwell_pct[(tp, cond, drv)] for cond, drv in BAR_KEYS]
     for tp in TP_LABELS],
    dtype=float
)


# ── ANOVA & pairwise ──────────────────────────────────────────────────────────

rows = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        rows.append({"subject": tp, "Mirror": cond, "Drive": f"D{drv}",
                     "dwell_pct": dwell_pct[(tp, cond, drv)]})
df_long = pd.DataFrame(rows)

aov   = pg.rm_anova(data=df_long.dropna(subset=["dwell_pct"]),
                    dv="dwell_pct", within=["Mirror", "Drive"],
                    subject="subject", detailed=True)
ph_md = pg.pairwise_tests(data=df_long.dropna(subset=["dwell_pct"]),
                           dv="dwell_pct", within=["Mirror", "Drive"],
                           subject="subject", padjust="holm")
ph_dm = pg.pairwise_tests(data=df_long.dropna(subset=["dwell_pct"]),
                           dv="dwell_pct", within=["Drive", "Mirror"],
                           subject="subject", padjust="holm")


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


def p_label(p):
    if pd.isna(p):  return "n.s."
    if p < 0.001:   return "p<0.001 ***"
    if p < 0.01:    return f"p={p:.3f} **"
    if p < 0.05:    return f"p={p:.3f} *"
    return "n.s."


def sig_bracket(ax, x1, x2, y, h, label, fontsize=8):
    is_sig = "*" in label
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=1.0 if is_sig else 0.6,
            color="black" if is_sig else "#b0b0b0",
            clip_on=False, zorder=8)
    ax.text((x1 + x2) / 2, y + h * 1.15, label,
            ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold" if is_sig else "normal",
            color="black" if is_sig else "#777777", zorder=8)


# ── Plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 5))
fig.suptitle(
    "Group-level mirror dwell time % — Reversing section (N=10, mean ± 95% CI)\n"
    f"Gap-fill ≤ {GAP_MS} ms  |  Glance threshold ≥ {MIN_MS} ms",
    fontsize=11, y=1.02,
)

means = []; cis = []
for xi, key in enumerate(BAR_KEYS):
    cond, drv = key
    col = mat[:, xi][~np.isnan(mat[:, xi])]
    m   = col.mean()
    ci  = 1.96 * col.std() / np.sqrt(len(col))
    means.append(m); cis.append(ci)

    ax.bar(X_POS[xi], m, width=0.35,
           color=AOI_COLORS[key],
           alpha=0.55, zorder=2, edgecolor="black", linewidth=0.5)
    ax.errorbar(X_POS[xi], m, yerr=ci,
                fmt="none", color="black",
                capsize=3, linewidth=0.6, zorder=5)

ax.set_xticks(X_POS)
ax.set_xticklabels([LABELS[k] for k in BAR_KEYS], fontsize=11)
ax.set_ylabel("Dwell time (%)", fontsize=11)
ax.set_facecolor("white")
ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.8)
ax.tick_params(labelsize=9)
for spine in ax.spines.values():
    spine.set_linewidth(0.6)
ax.set_xlim(0.5, 3.7)

# Significance brackets
ymax   = max(m + ci for m, ci in zip(means, cis))
yrange = ymax - min(means)
h_tick = yrange * 0.025
h_step = yrange * 0.18
y_base = ymax + yrange * 0.12
ax.set_ylim(0, y_base + 2.5 * h_step)

for x1, x2, level, p in brackets:
    fs = 7.5 if (x2 - x1) >= 1.5 else 8.0
    sig_bracket(ax, x1, x2, y_base + level * h_step, h_tick,
                p_label(p), fontsize=fs)

# Legend
handles = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k], alpha=0.85)
           for k in BAR_KEYS]
fig.legend(handles=handles, loc="lower center", ncol=4,
           fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.04))

out_path = os.path.join(out_dir, "barchart_dwell_rev.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved: {out_path}")
