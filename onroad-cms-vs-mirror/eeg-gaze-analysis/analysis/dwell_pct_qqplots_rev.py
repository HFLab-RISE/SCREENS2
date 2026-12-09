"""
QQ plots for reversing mirror dwell % — one panel per condition.
Includes Shapiro-Wilk W and p in each panel title.
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- data loading --------------------------------------------------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
os.makedirs(out_dir, exist_ok=True)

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
AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",
    ("CMS",    "2"): "#E91E63",
    ("Mirror", "1"): "#FFAB40",
    ("Mirror", "2"): "#E65100",
}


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


# -- QQ plots ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
fig.suptitle(
    "Q-Q plots — reversing mirror dwell time %\n"
    f"Gap-fill <= {GAP_MS} ms  |  Glance threshold >= {MIN_MS} ms  |  n=10 per condition",
    fontsize=12, y=1.01
)

axes_flat = axes.flatten()

for ax, key in zip(axes_flat, BAR_KEYS):
    cond, drv = key
    vals = np.array([dwell_pct[(tp, cond, drv)] for tp in TP_LABELS])
    vals = vals[~np.isnan(vals)]

    W, p = stats.shapiro(vals)

    # QQ plot using scipy
    (osm, osr), (slope, intercept, r) = stats.probplot(vals, dist="norm")

    col = AOI_COLORS[key]

    # Reference line
    x_line = np.array([osm[0], osm[-1]])
    ax.plot(x_line, slope * x_line + intercept,
            color="#888888", linewidth=1.2, linestyle="--", zorder=1,
            label="Normal ref.")

    # Data points
    ax.scatter(osm, osr, color=col, s=60, zorder=3,
               edgecolors="white", linewidths=0.6)

    # Label each point with TP name
    for xi, yi, tp in zip(osm, osr, sorted(TP_LABELS,
                          key=lambda t: dwell_pct[(t, cond, drv)])):
        ax.annotate(tp, (xi, yi),
                    textcoords="offset points", xytext=(5, 2),
                    fontsize=7, color="#444444", zorder=4)

    # Stars
    sig = " ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""

    ax.set_title(
        f"{LABELS[key]}\nShapiro-Wilk: W={W:.3f},  p={p:.4f}{sig}",
        fontsize=10,
        color="black" if p > 0.05 else "#b71c1c",
    )
    ax.set_xlabel("Theoretical quantiles", fontsize=9)
    ax.set_ylabel("Sample quantiles (%)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.yaxis.grid(True, alpha=0.2, linestyle="--")
    ax.xaxis.grid(True, alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)

    # Subtle background tint if non-normal
    if p < 0.05:
        ax.set_facecolor("#fff8f8")

plt.tight_layout()
out = os.path.join(out_dir, "qqplots_dwell_rev.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
