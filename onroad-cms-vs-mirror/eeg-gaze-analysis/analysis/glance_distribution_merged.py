"""
Distribution plots for glance RATE and glance DURATION — D1+D2 pooled.
CMS vs Mirror, driving and reversing sections.
n=20 per mirror type (10 TPs x 2 drives).

Outputs:
  All TPs (100ms)/Bar Charts/distribution_rate_merged.png
  All TPs (100ms)/Bar Charts/distribution_duration_merged.png
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore", category=RuntimeWarning)

base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 100
GAP_FILL_MS = 75
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]

MIRROR_COLORS = {"CMS": "#E91E63", "Mirror": "#E65100"}
MIRROR_LIGHT  = {"CMS": "#F48FB1", "Mirror": "#FFAB40"}


# -- Helpers -------------------------------------------------------------------

def section_mask(df, start_mk, end_mk):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains(start_mk, na=False)]
    e  = df[em.str.contains(end_mk,   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(False, index=df.index)
    return ((df["Timestamp"] >= s["Timestamp"].iloc[0]) &
            (df["Timestamp"] <= e["Timestamp"].iloc[0]))


def section_duration_min(df, start_mk, end_mk):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains(start_mk, na=False)]
    e  = df[em.str.contains(end_mk,   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 60000.0


def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    vals = np.array(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals); i = 0
    while i < n:
        if pd.isna(vals[i]) or str(vals[i]).strip() in ("No AoI", "no aoi", ""):
            j = i + 1
            while j < n and (pd.isna(vals[j]) or
                             str(vals[j]).strip() in ("No AoI", "no aoi", "")):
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


def get_glances(aoi_vals, timestamps):
    """Return list of glance durations (ms) >= MIN_GAZE_MS."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    chg    = np.empty(n, bool); chg[0] = True
    for k in range(1, n):
        chg[k] = vals[k] != vals[k - 1]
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


# -- Load all data -------------------------------------------------------------

print("Loading data...")

rate_drv = {}; rate_rev = {}
dur_drv  = {}; dur_rev  = {}

SECTIONS = {
    "drv": ("START_DRIVE",   "END_DRIVE"),
    "rev": ("START_REVERSE", "END_REVERSE"),
}

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            for d in [rate_drv, rate_rev, dur_drv, dur_rev]:
                d[(tp, cond, drv)] = np.nan
            continue

        df = pd.read_csv(fpath, low_memory=False)

        for sec_key, (smk, emk) in SECTIONS.items():
            mask    = section_mask(df, smk, emk)
            dur_min = section_duration_min(df, smk, emk)

            if not mask.any() or dur_min == 0:
                (rate_drv if sec_key == "drv" else rate_rev)[(tp, cond, drv)] = np.nan
                (dur_drv  if sec_key == "drv" else dur_rev )[(tp, cond, drv)] = np.nan
                continue

            df_s       = df.loc[mask].reset_index(drop=True)
            aoi_filled = fill_short_gaps(df_s[AOI_COL].values,
                                         df_s["Timestamp"].values)
            glances    = get_glances(aoi_filled, df_s["Timestamp"].values)

            rate_store = rate_drv if sec_key == "drv" else rate_rev
            dur_store  = dur_drv  if sec_key == "drv" else dur_rev

            rate_store[(tp, cond, drv)] = len(glances) / dur_min
            dur_store [(tp, cond, drv)] = np.mean(glances) if glances else np.nan

print("Done.")


# -- Plot function -------------------------------------------------------------

def get_merged(data_dict, mirror_type):
    """Pool D1 and D2 for a given mirror type — n up to 20."""
    vals = []
    for tp in TP_LABELS:
        for drv in ["1", "2"]:
            v = data_dict[(tp, mirror_type, drv)]
            if not np.isnan(v):
                vals.append(v)
    return np.array(vals)


def plot_merged_metric(drv_dict, rev_dict, metric_label, units, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        f"Distribution of {metric_label} — D1 + D2 pooled (n=20 per condition)\n"
        f"Gap-fill <= {GAP_FILL_MS} ms  |  Glance threshold >= {MIN_GAZE_MS} ms",
        fontsize=12, y=1.01
    )

    sections = [
        ("Driving section",   drv_dict,  axes[0]),
        ("Reversing section", rev_dict,  axes[1]),
    ]

    for sec_label, sec_dict, ax_row in sections:
        for ax, mirror_type in zip(ax_row, ["CMS", "Mirror"]):
            vals  = get_merged(sec_dict, mirror_type)
            col   = MIRROR_COLORS[mirror_type]
            light = MIRROR_LIGHT[mirror_type]

            if len(vals) < 3:
                ax.set_title(f"{sec_label} — {mirror_type}\nInsufficient data",
                             fontsize=9.5)
                ax.axis("off")
                continue

            mu   = np.mean(vals)
            sd   = np.std(vals, ddof=1)
            W, p = stats.shapiro(vals)
            sig  = " ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else ""

            x_range = np.linspace(max(0, vals.min() - sd * 0.6),
                                  vals.max() + sd * 0.6, 300)

            # Histogram
            ax.hist(vals, bins=8, density=True,
                    color=light, alpha=0.5, edgecolor="white",
                    linewidth=0.8, zorder=1, label="Histogram")

            # KDE
            kde   = gaussian_kde(vals, bw_method=0.35)
            kde_y = kde(x_range)
            ax.plot(x_range, kde_y, color=col, linewidth=2.5,
                    zorder=3, label="KDE (actual)")

            # Normal fit
            norm_y = stats.norm.pdf(x_range, mu, sd)
            ax.plot(x_range, norm_y, color="black", linewidth=1.5,
                    linestyle="--", zorder=4, label="Normal fit")

            # Mean line
            ax.axvline(mu, color=col, linewidth=1.2,
                       linestyle=":", alpha=0.8, zorder=2)

            # Rug
            ax.plot(vals, np.zeros_like(vals) - 0.001,
                    "|", color=col, markersize=12, markeredgewidth=1.8,
                    zorder=5, clip_on=False)

            ax.set_title(
                f"{sec_label}  —  {mirror_type} (D1+D2 pooled)\n"
                f"n={len(vals)}   Mean={mu:.2f} {units}   SD={sd:.2f}   "
                f"W={W:.3f}   p={p:.4f}{sig}",
                fontsize=9.5,
                color="black" if p > 0.05 else "#b71c1c",
            )
            ax.set_xlabel(f"{metric_label} ({units})", fontsize=9)
            ax.set_ylabel("Density", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.yaxis.grid(True, alpha=0.2, linestyle="--")
            ax.set_axisbelow(True)
            if p < 0.05:
                ax.set_facecolor("#fff8f8")

            if mirror_type == "CMS" and sec_label == "Driving section":
                ax.legend(fontsize=7.5, framealpha=0.7, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# -- Generate figures ----------------------------------------------------------

plot_merged_metric(
    rate_drv, rate_rev,
    metric_label="Glance rate",
    units="glances/min",
    out_path=os.path.join(out_dir, "distribution_rate_merged.png"),
)

plot_merged_metric(
    dur_drv, dur_rev,
    metric_label="Mean glance duration",
    units="ms",
    out_path=os.path.join(out_dir, "distribution_duration_merged.png"),
)
