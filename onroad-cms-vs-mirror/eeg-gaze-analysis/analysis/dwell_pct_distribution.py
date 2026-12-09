"""
Distribution plots for mirror dwell % — driving and reversing sections.
Each panel shows:
  - Histogram (binned counts)
  - KDE curve (smoothed density from actual data)
  - Fitted normal curve (what normal WOULD look like given mean/SD)
  - Rug plot (individual data points as tick marks at the bottom)
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- data loading --------------------------------------------------------------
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


def load_section(start_mk, end_mk):
    data = {}
    for tp in TP_LABELS:
        for key in BAR_KEYS:
            cond, drv = key
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                data[(tp, cond, drv)] = np.nan; continue
            df   = pd.read_csv(fpath, low_memory=False)
            mask = section_mask(df, start_mk, end_mk)
            if not mask.any():
                data[(tp, cond, drv)] = np.nan; continue
            df_s     = df.loc[mask].reset_index(drop=True)
            raw      = df_s[AOI_COL].values
            ts       = df_s["Timestamp"].values.astype(float)
            total_ms = ts[-1] - ts[0]
            if total_ms <= 0:
                data[(tp, cond, drv)] = np.nan; continue
            filled = fill_gaps(raw, ts)
            mir_ms = mirror_dwell_ms(filled, ts)
            data[(tp, cond, drv)] = 100.0 * mir_ms / total_ms
    return data


print("Loading data...")
drv_data = load_section("START_DRIVE",   "END_DRIVE")
rev_data = load_section("START_REVERSE", "END_REVERSE")
print("Done.")


# -- plot function -------------------------------------------------------------
def plot_distributions(section_data, section_label, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(
        f"Distribution of mirror dwell time % — {section_label}\n"
        f"Gap-fill <= {GAP_MS} ms  |  Glance threshold >= {MIN_MS} ms  |  n=10 per condition",
        fontsize=12, y=1.01
    )

    for ax, key in zip(axes.flatten(), BAR_KEYS):
        cond, drv = key
        vals = np.array([section_data[(tp, cond, drv)] for tp in TP_LABELS])
        vals = vals[~np.isnan(vals)]

        col  = AOI_COLORS[key]
        mu   = np.mean(vals)
        sd   = np.std(vals, ddof=1)
        W, p = stats.shapiro(vals)
        sig  = " ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""

        x_range = np.linspace(vals.min() - sd, vals.max() + sd, 200)

        # Histogram
        ax.hist(vals, bins=10, density=True,
                color=col, alpha=0.4, edgecolor="white", linewidth=0.8,
                zorder=1, label="Histogram")

        # KDE — smoothed curve of actual data shape
        if len(vals) > 2:
            kde = gaussian_kde(vals, bw_method=0.4)
            kde_y = kde(x_range)
            ax.plot(x_range, kde_y,
                    color=col, linewidth=2.5, zorder=3, label="KDE (actual)")

        # Fitted normal curve — what bell curve WOULD look like
        normal_curve = stats.norm.pdf(x_range, mu, sd)
        ax.plot(x_range, normal_curve,
                color="black", linewidth=1.5, linestyle="--",
                zorder=4, label="Normal fit")

        # Rug plot — individual data points as ticks at the bottom
        ax.plot(vals, np.zeros_like(vals) - 0.001,
                "|", color=col, markersize=12, markeredgewidth=1.8,
                zorder=5, clip_on=False)

        # Mean line
        ax.axvline(mu, color=col, linewidth=1.2, linestyle=":",
                   alpha=0.8, zorder=2)

        ax.set_title(
            f"{LABELS[key]}\n"
            f"Mean={mu:.1f}%  SD={sd:.1f}%   "
            f"W={W:.3f}  p={p:.4f}{sig}",
            fontsize=9.5,
            color="black" if p > 0.05 else "#b71c1c",
        )
        ax.set_xlabel("Mirror dwell time (%)", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.yaxis.grid(True, alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)
        if p < 0.05:
            ax.set_facecolor("#fff8f8")

        if key == BAR_KEYS[0]:
            ax.legend(fontsize=7.5, framealpha=0.7, loc="upper left")

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# -- generate both figures -----------------------------------------------------
out_drv = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts",
                        "distribution_dwell_drv.png")
out_rev = os.path.join(base_dir, "All TPs (100ms)", "Reversing",
                        "distribution_dwell_rev.png")

plot_distributions(drv_data, "Driving section",   out_drv)
plot_distributions(rev_data, "Reversing section", out_rev)
