"""
Aligned Rank Transform (ART) ANOVA -- reversing mirror dwell %.

ART procedure (Wobbrock et al. 2011 / Elkin et al. 2021):
  For each effect E:
    1. Align  : subtract all estimated effects EXCEPT E from Y
    2. Rank   : rank aligned values globally (across all 40 obs)
    3. ANOVA  : run rm-ANOVA on the ranks; read F/p for effect E only

  Alignment formulas (balanced 2x2, using empirical cell/marginal/grand means):
    aligned_Mirror     = Y - cell_mean + mirror_marginal_mean
    aligned_Drive      = Y - cell_mean + drive_marginal_mean
    aligned_Interaction= Y - mirror_marginal_mean - drive_marginal_mean + grand_mean

ART validity check (Wobbrock et al.):
  Aligned values must have ~0 sum in every cell for all effects
  OTHER than the one being tested.

Outputs: printed table comparing rm-ANOVA vs ART-ANOVA side by side.
"""

import os, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- data loading (identical to dwell_pct_anova_rev.py) -----------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_MS      = 100
GAP_MS      = 75
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]


def section_mask(df, s, e):
    em = df["EventMarker"].astype(str)
    rs = df[em.str.contains(s, na=False)]
    re = df[em.str.contains(e, na=False)]
    if len(rs) == 0 or len(re) == 0:
        return pd.Series(False, index=df.index)
    return ((df["Timestamp"] >= rs["Timestamp"].iloc[0]) &
            (df["Timestamp"] <= re["Timestamp"].iloc[0]))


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


# -- Build long-format DataFrame -----------------------------------------------
records = []
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        records.append({
            "subject": tp,
            "Mirror":  cond,
            "Drive":   f"D{drv}",
            "y":       dwell_pct[(tp, cond, drv)],
        })
df_long = pd.DataFrame(records).dropna(subset=["y"])
df_long["subject"] = df_long["subject"].astype(str)

# -- Compute means for alignment -----------------------------------------------
grand_mean = df_long["y"].mean()

cell_means   = df_long.groupby(["Mirror", "Drive"])["y"].mean()
mirror_means = df_long.groupby("Mirror")["y"].mean()
drive_means  = df_long.groupby("Drive")["y"].mean()

df_long["cell_mean"]   = df_long.apply(
    lambda r: cell_means[(r["Mirror"], r["Drive"])], axis=1)
df_long["mirror_mean"] = df_long["Mirror"].map(mirror_means)
df_long["drive_mean"]  = df_long["Drive"].map(drive_means)

# -- ART alignment -------------------------------------------------------------
df_long["aligned_Mirror"] = df_long["y"] - df_long["cell_mean"] + df_long["mirror_mean"]
df_long["aligned_Drive"]  = df_long["y"] - df_long["cell_mean"] + df_long["drive_mean"]
df_long["aligned_Inter"]  = (df_long["y"]
                              - df_long["mirror_mean"]
                              - df_long["drive_mean"]
                              + grand_mean)

# -- Rank globally (all 40 observations) ---------------------------------------
df_long["rank_Mirror"] = rankdata(df_long["aligned_Mirror"].values)
df_long["rank_Drive"]  = rankdata(df_long["aligned_Drive"].values)
df_long["rank_Inter"]  = rankdata(df_long["aligned_Inter"].values)

# -- ART validity check --------------------------------------------------------
print("\n=== ART validity check ===")
print("Cell sums of aligned values should be ~0 for effects NOT being tested.")
for effect, col in [("Mirror", "aligned_Mirror"),
                    ("Drive",  "aligned_Drive"),
                    ("Inter",  "aligned_Inter")]:
    sums = df_long.groupby(["Mirror", "Drive"])[col].sum()
    print(f"\n  Aligned for {effect} — cell sums:")
    for (m, d), s in sums.items():
        print(f"    {m} {d}: {s:+.4f}")

# -- rm-ANOVA on each set of ranks (ART-ANOVA) ---------------------------------
def run_art_anova(dv):
    return pg.rm_anova(
        data=df_long, dv=dv,
        within=["Mirror", "Drive"],
        subject="subject", detailed=True,
    )

aov_m = run_art_anova("rank_Mirror")
aov_d = run_art_anova("rank_Drive")
aov_i = run_art_anova("rank_Inter")

def get_row(aov, source):
    row = aov[aov["Source"] == source].iloc[0]
    p   = row["p_GG_corr"] if pd.notna(row.get("p_GG_corr", np.nan)) else row["p_unc"]
    return row["F"], p

F_mirror, p_mirror = get_row(aov_m, "Mirror")
F_drive,  p_drive  = get_row(aov_d, "Drive")
F_inter,  p_inter  = get_row(aov_i, "Mirror * Drive")

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "n.s."

# -- ART pairwise (Wilcoxon on ranks, Holm-corrected) -------------------------
# Use ranked aligned values for each pairwise contrast
def ranked_vals(effect_col, cond, drv):
    mask = (df_long["Mirror"] == cond) & (df_long["Drive"] == drv)
    return df_long.loc[mask].sort_values("subject")[effect_col].values

from scipy.stats import wilcoxon

pairs = [
    ("CMS",   "D1", "CMS",    "D2", "rank_Mirror", "CMS D1 vs CMS D2"),
    ("Mirror","D1", "Mirror", "D2", "rank_Mirror", "Mirror D1 vs Mirror D2"),
    ("CMS",   "D1", "Mirror", "D1", "rank_Drive",  "CMS D1 vs Mirror D1"),
    ("CMS",   "D2", "Mirror", "D2", "rank_Drive",  "CMS D2 vs Mirror D2"),
]

raw_ps = []
for m1, d1, m2, d2, rank_col, lbl in pairs:
    a = ranked_vals(rank_col, m1, d1)
    b = ranked_vals(rank_col, m2, d2)
    _, p = wilcoxon(a, b, alternative="two-sided", nan_policy="omit")
    raw_ps.append(p)

# Holm step-down
order   = np.argsort(raw_ps)
n_tests = len(raw_ps)
holm_ps = np.array(raw_ps, dtype=float)
for rank_i, idx in enumerate(order):
    holm_ps[idx] = min(1.0, raw_ps[idx] * (n_tests - rank_i))
for i in range(1, n_tests):
    holm_ps[order[i]] = max(holm_ps[order[i]], holm_ps[order[i - 1]])

# -- Print results -------------------------------------------------------------
print("\n\n=== ART-ANOVA results (reversing mirror dwell %) ===")
print(f"\n  {'Source':<22}  {'F':>7}  {'p (GG-corr)':>12}  {'Sig':>5}")
print(f"  {'-'*22}  {'-'*7}  {'-'*12}  {'-'*5}")
print(f"  {'Mirror':<22}  {F_mirror:>7.3f}  {p_mirror:>12.4f}  {stars(p_mirror):>5}")
print(f"  {'Drive':<22}  {F_drive:>7.3f}  {p_drive:>12.4f}  {stars(p_drive):>5}")
print(f"  {'Mirror x Drive':<22}  {F_inter:>7.3f}  {p_inter:>12.4f}  {stars(p_inter):>5}")

print(f"\n  Pairwise (Wilcoxon on ART ranks, Holm-corrected):")
print(f"  {'Comparison':<30}  {'p (raw)':>9}  {'p (Holm)':>9}  {'Sig':>5}")
for i, (_, __, ___, ____, _____, lbl) in enumerate(pairs):
    print(f"  {lbl:<30}  {raw_ps[i]:>9.4f}  {holm_ps[i]:>9.4f}  {stars(holm_ps[i]):>5}")

print("\n\n=== Side-by-side comparison ===")
print(f"  {'Effect':<28}  {'rm-ANOVA p':>12}  {'Wilcoxon p':>12}  {'ART-ANOVA p':>12}")
print(f"  {'-'*28}  {'-'*12}  {'-'*12}  {'-'*12}")
param_ps   = [0.3614, 0.0540, 0.0126]
wilcox_ps  = [None, None, 0.0371]   # interaction from Wilcoxon contrast
art_ps     = [p_mirror, p_drive, p_inter]
labels     = ["Mirror main", "Drive main", "Mirror x Drive"]
for lbl, pp, wp, ap in zip(labels, param_ps, wilcox_ps, art_ps):
    wp_str = f"{wp:.4f} {stars(wp)}" if wp is not None else "      -"
    print(f"  {lbl:<28}  {pp:.4f} {stars(pp):>5}  {wp_str:>12}  {ap:.4f} {stars(ap):>5}")

print(f"\n  Pairwise contrasts:")
ph_param = {"CMS D1 vs CMS D2":       (0.5582, "n.s."),
            "Mirror D1 vs Mirror D2":  (0.0127, "*"),
            "CMS D1 vs Mirror D1":     (0.1430, "n.s."),
            "CMS D2 vs Mirror D2":     (0.8115, "n.s.")}
ph_wilcox = {"CMS D1 vs CMS D2":      (1.0000, "n.s."),
             "Mirror D1 vs Mirror D2": (0.0078, "**"),
             "CMS D1 vs Mirror D1":    (0.2520, "n.s."),
             "CMS D2 vs Mirror D2":    (1.0000, "n.s.")}
print(f"  {'Comparison':<30}  {'rm-ANOVA':>10}  {'Wilcoxon':>10}  {'ART':>10}")
for i, (_, __, ___, ____, _____, lbl) in enumerate(pairs):
    pp, ps   = ph_param[lbl]
    wp, ws   = ph_wilcox[lbl]
    ap, as_  = holm_ps[i], stars(holm_ps[i])
    print(f"  {lbl:<30}  {pp:.4f} {ps:>4}  {wp:.4f} {ws:>4}  {ap:.4f} {as_:>4}")
