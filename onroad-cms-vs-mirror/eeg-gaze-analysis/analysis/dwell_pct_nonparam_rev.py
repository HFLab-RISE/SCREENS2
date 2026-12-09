"""
Non-parametric check for reversing dwell % — mirrors the parametric rm-ANOVA
in dwell_pct_anova_rev.py.

Tests run:
  1. Friedman omnibus on the 4 within-subject conditions.
  2. Pairwise Wilcoxon signed-rank (Holm-corrected) for the same 4 contrasts
     shown on the boxplot.
  3. Wilcoxon on the per-subject interaction contrast:
       delta = (Mirror_D2 - Mirror_D1) - (CMS_D2 - CMS_D1)
     This directly tests whether the Drive effect differs between mirror types.
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- re-use the exact same data loading as dwell_pct_anova_rev.py -------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_MS      = 100
GAP_MS      = 75
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]
LABELS = {
    ("CMS",    "1"): "CMS D1",
    ("CMS",    "2"): "CMS D2",
    ("Mirror", "1"): "Mirror D1",
    ("Mirror", "2"): "Mirror D2",
}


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
    chg = np.empty(n, bool); chg[0] = True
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


dwell_pct = {}
for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            dwell_pct[(tp, cond, drv)] = np.nan; continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = section_mask(df, "START_REVERSE", "END_REVERSE")
        if not mask.any():
            dwell_pct[(tp, cond, drv)] = np.nan; continue
        df_s     = df.loc[mask].reset_index(drop=True)
        raw      = df_s[AOI_COL].values
        ts       = df_s["Timestamp"].values.astype(float)
        total_ms = ts[-1] - ts[0]
        if total_ms <= 0:
            dwell_pct[(tp, cond, drv)] = np.nan; continue
        filled  = fill_gaps(raw, ts)
        mir_ms  = mirror_dwell_ms(filled, ts)
        dwell_pct[(tp, cond, drv)] = 100.0 * mir_ms / total_ms

# -- Build arrays --------------------------------------------------------------
cms_d1  = np.array([dwell_pct[(tp, "CMS",    "1")] for tp in TP_LABELS])
cms_d2  = np.array([dwell_pct[(tp, "CMS",    "2")] for tp in TP_LABELS])
mir_d1  = np.array([dwell_pct[(tp, "Mirror", "1")] for tp in TP_LABELS])
mir_d2  = np.array([dwell_pct[(tp, "Mirror", "2")] for tp in TP_LABELS])

print("\n=== Non-parametric analysis: reversing mirror dwell % ===\n")
print("Cell means (%):")
for arr, lbl in [(cms_d1, "CMS D1"), (cms_d2, "CMS D2"),
                 (mir_d1, "Mirror D1"), (mir_d2, "Mirror D2")]:
    print(f"  {lbl:<12}  {np.nanmean(arr):.2f}%  (median {np.nanmedian(arr):.2f}%)")

# ── 1. Friedman omnibus ───────────────────────────────────────────────────────
print("\n-- 1. Friedman omnibus (4 conditions) --------------------------------")
# Build long-format for pingouin
rows = []
for ti, tp in enumerate(TP_LABELS):
    for key in BAR_KEYS:
        cond, drv = key
        rows.append({"subject": tp,
                     "condition": LABELS[key],
                     "dwell_pct": dwell_pct[(tp, cond, drv)]})
df_long = pd.DataFrame(rows).dropna(subset=["dwell_pct"])

friedman_res = pg.friedman(data=df_long, dv="dwell_pct",
                           within="condition", subject="subject")
print(friedman_res.to_string(index=False))

# ── 2. Pairwise Wilcoxon + Holm ───────────────────────────────────────────────
print("\n-- 2. Pairwise Wilcoxon signed-rank (Holm-corrected) -----------------")
pairs = [
    ("CMS D1",    "CMS D2",    cms_d1,  cms_d2),
    ("Mirror D1", "Mirror D2", mir_d1,  mir_d2),
    ("CMS D1",    "Mirror D1", cms_d1,  mir_d1),
    ("CMS D2",    "Mirror D2", cms_d2,  mir_d2),
]
pair_labels = [f"{a} vs {b}" for a, b, _, __ in pairs]
raw_ps      = []
for a_lbl, b_lbl, a_arr, b_arr in pairs:
    _, p = stats.wilcoxon(a_arr, b_arr, alternative="two-sided",
                          nan_policy="omit")
    raw_ps.append(p)

# Holm correction
order   = np.argsort(raw_ps)
n_tests = len(raw_ps)
holm_ps = np.array(raw_ps, dtype=float)
for rank, idx in enumerate(order):
    holm_ps[idx] = min(1.0, raw_ps[idx] * (n_tests - rank))
# monotonicity enforcement (standard Holm step-down)
for i in range(1, n_tests):
    holm_ps[order[i]] = max(holm_ps[order[i]], holm_ps[order[i-1]])

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "n.s."

print(f"  {'Comparison':<30}  {'p (uncorr)':>10}  {'p (Holm)':>10}  {'':>5}")
for i, (a_lbl, b_lbl, _, __) in enumerate(pairs):
    lbl = f"{a_lbl} vs {b_lbl}"
    print(f"  {lbl:<30}  {raw_ps[i]:>10.4f}  {holm_ps[i]:>10.4f}  {stars(holm_ps[i]):>5}")

# ── 3. Interaction contrast ───────────────────────────────────────────────────
print("\n-- 3. Interaction contrast (Wilcoxon on per-subject delta) -----------")
print("   delta_i = (Mirror_D2 - Mirror_D1) - (CMS_D2 - CMS_D1)")
delta_mirror = mir_d2 - mir_d1
delta_cms    = cms_d2 - cms_d1
interaction  = delta_mirror - delta_cms
print(f"   Per-subject interaction values: {np.round(interaction, 2)}")
print(f"   Median interaction: {np.nanmedian(interaction):.2f}%  "
      f"(Mean: {np.nanmean(interaction):.2f}%)")
stat, p_int = stats.wilcoxon(interaction, alternative="two-sided",
                              nan_policy="omit")
print(f"   Wilcoxon statistic W = {stat:.1f},  p = {p_int:.4f}  {stars(p_int)}")

# ── Summary comparison ────────────────────────────────────────────────────────
print("\n=== Summary: parametric vs non-parametric ===")
print(f"  {'Effect':<28}  {'rm-ANOVA':>12}  {'Non-param':>12}")
print(f"  {'Mirror main':<28}  {'p=0.3614 n.s.':>12}  {'(see below)':>12}")
print(f"  {'Drive main':<28}  {'p=0.0540 n.s.':>12}  {'(see below)':>12}")
print(f"  {'Mirror x Drive interaction':<28}  {'p=0.0126 *':>12}  {f'p={p_int:.4f} {stars(p_int)}':>12}")
print(f"  {'Mirror D1 vs D2 (Holm)':<28}  {'p=0.0127 *':>12}  {f'p={holm_ps[1]:.4f} {stars(holm_ps[1])}':>12}")
print(f"  {'CMS D1 vs D2 (Holm)':<28}  {'p=0.5582 n.s.':>12}  {f'p={holm_ps[0]:.4f} {stars(holm_ps[0])}':>12}")
print(f"  {'CMS D1 vs Mirror D1 (Holm)':<28}  {'p=0.1430 n.s.':>12}  {f'p={holm_ps[2]:.4f} {stars(holm_ps[2])}':>12}")
print(f"  {'CMS D2 vs Mirror D2 (Holm)':<28}  {'p=0.8115 n.s.':>12}  {f'p={holm_ps[3]:.4f} {stars(holm_ps[3])}':>12}")
