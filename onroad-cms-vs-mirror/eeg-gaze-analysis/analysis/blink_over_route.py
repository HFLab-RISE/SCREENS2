"""
Blink rate and blink duration over the 100 km driving route.

Blink detection from ET_EyelidOpening:
  - Blink = consecutive frames where ET_EyelidOpening < BLINK_THRESH
  - Valid blink: duration between MIN_BLINK_MS and MAX_BLINK_MS
  - BLINK_THRESH = 0.005  -> ~17 blinks/min (physiological normal)

X-axis: elapsed minutes from START_DRIVE, in BIN_MIN-minute windows.
Lines: one per condition (CMS D1, CMS D2, Mirror D1, Mirror D2).
Shading: ±1 SE across TPs.

Outputs saved to All TPs (100ms)/Bar Charts/:
  blink_rate_over_route.png
  blink_duration_over_route.png
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=RuntimeWarning)

base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts")
os.makedirs(out_dir, exist_ok=True)

# -- Settings ------------------------------------------------------------------
BLINK_THRESH = 0.005    # EyelidOpening threshold for blink detection
MIN_BLINK_MS = 50       # shortest valid blink
MAX_BLINK_MS = 500      # longest valid blink (excludes closures/artifacts)
BIN_MIN      = 5        # time window size in minutes
MAX_MIN      = 100      # cap x-axis (all drives are ~101-107 min)

BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS = [f"TP{i}" for i in range(1, 11) if i != 4]  # TP4 excluded: bad tracking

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
LINE_STYLES = {
    ("CMS",    "1"): (0, ()),        # solid
    ("CMS",    "2"): (0, (5, 2)),    # dashed
    ("Mirror", "1"): (0, ()),        # solid
    ("Mirror", "2"): (0, (5, 2)),    # dashed
}

bin_edges  = np.arange(0, MAX_MIN + BIN_MIN, BIN_MIN)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
n_bins     = len(bin_centers)


# -- Helpers -------------------------------------------------------------------

def section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return None, None
    return s["Timestamp"].iloc[0], e["Timestamp"].iloc[0]


def detect_blinks(el_vals, ts_vals):
    el = np.asarray(el_vals, dtype=float)
    ts = np.asarray(ts_vals, dtype=float)
    n  = len(el)
    starts, durations = [], []
    i = 0
    while i < n:
        if el[i] < BLINK_THRESH:
            j = i + 1
            while j < n and el[j] < BLINK_THRESH:
                j += 1
            dur = ts[j - 1] - ts[i]
            if MIN_BLINK_MS <= dur <= MAX_BLINK_MS:
                starts.append(ts[i])
                durations.append(dur)
            i = j
        else:
            i += 1
    return np.array(starts), np.array(durations)


def bin_blinks(blink_starts, blink_durs, t_start_ms):
    """Bin blinks into BIN_MIN-minute windows. Returns rate(blinks/min) and mean dur(ms)."""
    elapsed_min = (blink_starts - t_start_ms) / 60000.0
    rates = np.full(n_bins, np.nan)
    durs  = np.full(n_bins, np.nan)
    for bi in range(n_bins):
        lo, hi = bin_edges[bi], bin_edges[bi + 1]
        mask = (elapsed_min >= lo) & (elapsed_min < hi)
        n_in = mask.sum()
        rates[bi] = n_in / BIN_MIN
        if n_in > 0:
            durs[bi] = np.mean(blink_durs[mask])
    return rates, durs


# -- Load & compute ------------------------------------------------------------

print("Loading and computing blinks...")

# rate_arr[key][tp_idx, bin_idx]  dur_arr[key][tp_idx, bin_idx]
rate_arr = {k: np.full((len(TP_LABELS), n_bins), np.nan) for k in BAR_KEYS}
dur_arr  = {k: np.full((len(TP_LABELS), n_bins), np.nan) for k in BAR_KEYS}

for ti, tp in enumerate(TP_LABELS):
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, low_memory=False)
        t_start, t_end = section_mask(df)
        if t_start is None:
            continue
        mask = (df["Timestamp"] >= t_start) & (df["Timestamp"] <= t_end)
        df_s = df.loc[mask].reset_index(drop=True)
        el   = pd.to_numeric(df_s["ET_EyelidOpening"], errors="coerce")
        el   = el.fillna(el.median()).values
        ts   = df_s["Timestamp"].values.astype(float)

        blink_starts, blink_durs = detect_blinks(el, ts)
        r, d = bin_blinks(blink_starts, blink_durs, t_start)
        rate_arr[key][ti] = r
        dur_arr [key][ti] = d
        print(f"  {tp} {cond} D{drv}: {len(blink_starts)} blinks, "
              f"{len(blink_starts)/((t_end-t_start)/60000):.1f}/min, "
              f"mean dur {np.mean(blink_durs):.0f}ms")

print("Done.")


# -- Plot function -------------------------------------------------------------

def plot_metric(arr_dict, ylabel, title, out_path, ylim=None):
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle(title, fontsize=12, y=1.01)

    for key in BAR_KEYS:
        col   = AOI_COLORS[key]
        lbl   = LABELS[key]
        ls    = LINE_STYLES[key]
        mat   = arr_dict[key]          # shape (n_tp, n_bins)

        # only bins where at least 3 TPs have data
        n_valid = np.sum(~np.isnan(mat), axis=0)
        mean    = np.nanmean(mat, axis=0)
        se      = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(n_valid)

        # mask bins with < 3 TPs
        good = n_valid >= 3
        x    = bin_centers[good]
        m    = mean[good]
        s    = se[good]

        ax.plot(x, m, color=col, linewidth=2, linestyle=ls,
                label=lbl, zorder=3)

    ax.set_xlabel("Elapsed time in driving section (min)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(0, MAX_MIN)
    ax.set_ylim(bottom=0)
    if ylim:
        ax.set_ylim(ylim)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)

    # x-tick every 10 min
    ax.set_xticks(np.arange(0, MAX_MIN + 1, 10))

    # vertical midpoint marker
    ax.axvline(50, color="#aaaaaa", linewidth=0.8, linestyle=":",
               zorder=1, label="_nolegend_")
    ax.text(50.5, ax.get_ylim()[1] * 0.98, "~50 km",
            fontsize=8, color="#888888", va="top")

    legend = ax.legend(loc="upper right", fontsize=9.5, framealpha=0.85,
                       ncol=2, title="Condition", title_fontsize=9.5)

    note = (f"Blink detection: EyelidOpening < {BLINK_THRESH}  |  "
            f"{MIN_BLINK_MS}–{MAX_BLINK_MS} ms  |  "
            f"{BIN_MIN}-min bins  |  mean across n=9 TPs (TP4 excluded: bad tracking)")
    fig.text(0.5, -0.04, note, ha="center", fontsize=8, color="#555555")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# -- Generate figures ----------------------------------------------------------

plot_metric(
    rate_arr,
    ylabel="Blink rate (blinks/min)",
    title="Blink rate over the driving route — all conditions (TP1–10)",
    out_path=os.path.join(out_dir, "blink_rate_over_route.png"),
    ylim=(0, 55),
)

plot_metric(
    dur_arr,
    ylabel="Mean blink duration (ms)",
    title="Mean blink duration over the driving route — all conditions (TP1–10)",
    out_path=os.path.join(out_dir, "blink_duration_over_route.png"),
    ylim=(0, 200),
)
