"""
Threshold sensitivity analysis — reversing section (TP1-10).

Produces two figures (saved to All TPs/):
  threshold_sensitivity_reversing.png          — raw (no gap fill)
  threshold_sensitivity_reversing_gapfill75.png — 75 ms No-AoI gap-fill applied

For each TP, sweeps the minimum glance duration filter from 0 to 500 ms
and plots how glance rate (glances/min) and mean glance duration (ms)
change with the threshold.

Each subplot (2x5 grid, one per TP):
  Left  y-axis (blue)   : glances/min — mean across 4 conditions (solid line)
                          shaded band  = min/max range across conditions
  Right y-axis (orange) : mean glance duration (ms) — same layout
  Vertical dashed lines : marks at 50 ms and 100 ms (our two tested thresholds)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -- Paths -------------------------------------------------------------------
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]
THRESHOLDS  = np.arange(0, 525, 25)   # 0, 25, 50, ..., 500 ms
GAP_FILL_MS = 75                       # bridge No-AoI gaps shorter than this


# -- Helpers -----------------------------------------------------------------

def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    """Bridge 'No AoI' / NaN runs shorter than max_gap_ms that are
    sandwiched between the same mirror AOI on both sides."""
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
            if (gap_dur <= max_gap_ms
                    and prev_v in MIRROR_VALS
                    and next_v == prev_v):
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


def compute_metrics(aoi_vals, timestamps, threshold):
    """Return (n_glances, mean_dur_ms) for mirror glances >= threshold ms."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0, np.nan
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
        if dur >= threshold:
            durs.append(dur)
    return len(durs), (np.mean(durs) if durs else np.nan)


# -- Pre-load raw gaze data per condition ------------------------------------
# Store both raw and gap-filled AOI arrays so we run one CSV read pass only.

raw_aoi  = {}   # (tp, cond, drv) -> raw aoi array
fill_aoi = {}   # (tp, cond, drv) -> gap-filled aoi array
ts_arr   = {}   # (tp, cond, drv) -> timestamp array
dur_min  = {}   # (tp, cond, drv) -> reversing duration (min)

print("Loading data...")
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            raw_aoi[(tp, cond, drv)]  = np.array([])
            fill_aoi[(tp, cond, drv)] = np.array([])
            ts_arr[(tp, cond, drv)]   = np.array([])
            dur_min[(tp, cond, drv)]  = 0.0
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        dm   = reverse_duration_min(df)
        mask = reverse_section_mask(df)
        df_r = df.loc[mask].reset_index(drop=True)
        if len(df_r) == 0:
            raw_aoi[(tp, cond, drv)]  = np.array([])
            fill_aoi[(tp, cond, drv)] = np.array([])
            ts_arr[(tp, cond, drv)]   = np.array([])
            dur_min[(tp, cond, drv)]  = 0.0
            continue
        aoi_raw    = df_r[AOI_COL].values
        timestamps = df_r["Timestamp"].values
        raw_aoi[(tp, cond, drv)]  = aoi_raw
        fill_aoi[(tp, cond, drv)] = fill_short_gaps(aoi_raw, timestamps)
        ts_arr[(tp, cond, drv)]   = timestamps
        dur_min[(tp, cond, drv)]  = dm
    print(f"  {tp} loaded")


# -- Sweep thresholds — for both raw and gap-filled --------------------------

def sweep(aoi_dict):
    """Return results[tp][ci] = (rates_array, durs_array) over THRESHOLDS."""
    res = {}
    for tp in TP_LABELS:
        res[tp] = {}
        for ci, (cond, drv) in enumerate(BAR_KEYS):
            aoi_vals   = aoi_dict[(tp, cond, drv)]
            timestamps = ts_arr[(tp, cond, drv)]
            dm         = dur_min[(tp, cond, drv)]
            rates, durs = [], []
            for thr in THRESHOLDS:
                n_gl, mean_d = compute_metrics(aoi_vals, timestamps, thr)
                rates.append(n_gl / dm if dm > 0 else np.nan)
                durs.append(mean_d)
            res[tp][ci] = (np.array(rates), np.array(durs))
    return res

print("Sweeping thresholds 0-500 ms (raw)...")
results_raw  = sweep(raw_aoi)
print("Sweeping thresholds 0-500 ms (gap-filled)...")
results_fill = sweep(fill_aoi)


# -- Plot helper -------------------------------------------------------------

COLOR_RATE = "#1565C0"
COLOR_DUR  = "#E65100"


def make_figure(results, title_suffix, note):
    fig, axes = plt.subplots(2, 5, figsize=(26, 10))
    fig.suptitle(
        f"Threshold sensitivity — reversing section (TP1-10){title_suffix}\n"
        "How glance rate (glances/min) and mean glance duration change "
        "with the minimum glance filter (0–500 ms)",
        fontsize=13, y=1.01
    )

    for idx, tp in enumerate(TP_LABELS):
        ax_r = axes[idx // 5][idx % 5]
        ax_d = ax_r.twinx()

        rate_mat = np.array([results[tp][ci][0] for ci in range(4)])
        dur_mat  = np.array([results[tp][ci][1] for ci in range(4)])

        mean_rate = np.nanmean(rate_mat, axis=0)
        min_rate  = np.nanmin(rate_mat,  axis=0)
        max_rate  = np.nanmax(rate_mat,  axis=0)
        mean_dur  = np.nanmean(dur_mat,  axis=0)
        min_dur   = np.nanmin(dur_mat,   axis=0)
        max_dur   = np.nanmax(dur_mat,   axis=0)

        ax_r.plot(THRESHOLDS, mean_rate, color=COLOR_RATE, lw=2.0, zorder=4)
        ax_r.fill_between(THRESHOLDS, min_rate, max_rate,
                          color=COLOR_RATE, alpha=0.12, zorder=2)

        ax_d.plot(THRESHOLDS, mean_dur, color=COLOR_DUR, lw=2.0,
                  linestyle="--", zorder=4)
        ax_d.fill_between(THRESHOLDS, min_dur, max_dur,
                          color=COLOR_DUR, alpha=0.12, zorder=2)

        for thr, label in [(50, "50 ms"), (100, "100 ms")]:
            ax_r.axvline(thr, color="#555555", lw=0.9, linestyle=":",
                         zorder=3, alpha=0.8)
            ax_r.text(thr + 6, ax_r.get_ylim()[1] * 0.97, label,
                      fontsize=6, color="#555555", va="top")

        ax_r.set_title(tp, fontsize=10, fontweight="bold")
        ax_r.set_xlim(0, 500)
        ax_r.set_ylim(bottom=0)
        ax_d.set_ylim(bottom=0)
        ax_r.tick_params(axis="y", labelcolor=COLOR_RATE, labelsize=7)
        ax_d.tick_params(axis="y", labelcolor=COLOR_DUR,  labelsize=7)
        ax_r.xaxis.grid(True, alpha=0.2, linestyle="--")
        ax_r.set_axisbelow(True)

        if idx % 5 == 0:
            ax_r.set_ylabel("Glance rate (glances/min)", fontsize=8,
                            color=COLOR_RATE)
        if idx % 5 == 4:
            ax_d.set_ylabel("Mean glance duration (ms)", fontsize=8,
                            color=COLOR_DUR)
        if idx // 5 == 1:
            ax_r.set_xlabel("Min glance threshold (ms)", fontsize=8)

    line_rate = mlines.Line2D([], [], color=COLOR_RATE, lw=2,
                               label="Glance rate (glances/min)  [left axis]")
    line_dur  = mlines.Line2D([], [], color=COLOR_DUR,  lw=2, linestyle="--",
                               label="Mean glance duration (ms)  [right axis]")
    band      = mpatches.Patch(color="#888888", alpha=0.25,
                                label="Min–max range across 4 conditions")
    vline     = mlines.Line2D([], [], color="#555555", lw=0.9, linestyle=":",
                               label="50 ms / 100 ms thresholds")
    handles   = [line_rate, line_dur, band, vline]
    ncol      = 4
    if note:
        handles.append(mpatches.Patch(color="none", label=note))
        ncol = 5

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    fig.legend(handles=handles, loc="lower center", ncol=ncol,
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.01))
    return fig


# -- Save both figures -------------------------------------------------------

fig_raw = make_figure(results_raw,  title_suffix="",
                      note=None)
out_raw = os.path.join(out_dir, "threshold_sensitivity_reversing.png")
fig_raw.savefig(out_raw, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out_raw}")

fig_fill = make_figure(results_fill,
                       title_suffix="  |  75 ms gap-fill applied",
                       note="75 ms No-AoI gap-fill applied")
out_fill = os.path.join(out_dir, "threshold_sensitivity_reversing_gapfill75.png")
fig_fill.savefig(out_fill, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_fill}")
