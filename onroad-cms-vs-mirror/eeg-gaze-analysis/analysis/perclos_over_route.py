"""
PERCLOS (P80) over the 100 km driving route — all conditions.

PERCLOS definition used here (P80 standard):
  - Per session: compute 95th percentile of ET_EyelidOpening as "fully open" reference
  - Closure threshold = 20% of reference (i.e. eye >= 80% closed)
  - PERCLOS(bin) = % of frames in that bin where EyelidOpening <= threshold

Typical interpretation:
  PERCLOS < 8%   : alert
  PERCLOS 8-15%  : mild drowsiness
  PERCLOS > 15%  : significant drowsiness

Threshold is computed per-session so individual differences in eyelid
opening scale are normalised.

X-axis : elapsed minutes from START_DRIVE, in BIN_MIN-minute windows.
Lines  : one per condition (CMS D1, CMS D2, Mirror D1, Mirror D2).

Output saved to All TPs (100ms)/Bar Charts/perclos_over_route.png
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts")
os.makedirs(out_dir, exist_ok=True)

# -- Settings ------------------------------------------------------------------
OPEN_PCT   = 95     # percentile used as "fully open" reference
CLOSE_FRAC = 0.20   # fraction of open reference = P80 closure threshold
BIN_MIN    = 5      # time window in minutes
MAX_MIN    = 100    # cap x-axis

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
    ("CMS",    "1"): (0, ()),
    ("CMS",    "2"): (0, (5, 2)),
    ("Mirror", "1"): (0, ()),
    ("Mirror", "2"): (0, (5, 2)),
}

bin_edges   = np.arange(0, MAX_MIN + BIN_MIN, BIN_MIN)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
n_bins      = len(bin_centers)


# -- Helpers -------------------------------------------------------------------

def get_drive_bounds(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return None, None
    return s["Timestamp"].iloc[0], e["Timestamp"].iloc[0]


def compute_perclos(el_vals, ts_vals, t_start_ms):
    """Return per-bin PERCLOS (%) using per-session P80 threshold."""
    el = np.asarray(el_vals, dtype=float)
    ts = np.asarray(ts_vals, dtype=float)

    # Per-session open reference and closure threshold
    ref    = np.percentile(el, OPEN_PCT)
    thresh = ref * CLOSE_FRAC
    closed = el <= thresh

    elapsed_min = (ts - t_start_ms) / 60000.0
    perclos = np.full(n_bins, np.nan)

    for bi in range(n_bins):
        lo, hi = bin_edges[bi], bin_edges[bi + 1]
        mask   = (elapsed_min >= lo) & (elapsed_min < hi)
        if mask.sum() >= 10:   # need at least 10 frames (~167ms) in bin
            perclos[bi] = 100.0 * closed[mask].mean()

    return perclos, thresh


# -- Load & compute ------------------------------------------------------------

print("Loading data and computing PERCLOS...")

perclos_arr = {k: np.full((len(TP_LABELS), n_bins), np.nan) for k in BAR_KEYS}

for ti, tp in enumerate(TP_LABELS):
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, low_memory=False)
        t_start, t_end = get_drive_bounds(df)
        if t_start is None:
            continue
        mask = (df["Timestamp"] >= t_start) & (df["Timestamp"] <= t_end)
        df_s = df.loc[mask].reset_index(drop=True)
        el   = pd.to_numeric(df_s["ET_EyelidOpening"], errors="coerce")
        el   = el.ffill().bfill().values
        ts   = df_s["Timestamp"].values.astype(float)

        pc_bins, thresh = compute_perclos(el, ts, t_start)
        perclos_arr[key][ti] = pc_bins

        overall = 100.0 * (el <= thresh).mean()
        print(f"  {tp} {cond} D{drv}: thresh={thresh:.5f}, "
              f"PERCLOS overall={overall:.2f}%")

print("Done.")


# -- Plot ----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 5))
fig.suptitle(
    "PERCLOS (P80) over the driving route — all conditions (TP1–10)",
    fontsize=12, y=1.01
)

for key in BAR_KEYS:
    col  = AOI_COLORS[key]
    lbl  = LABELS[key]
    ls   = LINE_STYLES[key]
    mat  = perclos_arr[key]

    # Individual TP lines — dimmed in background
    for ti in range(len(TP_LABELS)):
        row  = mat[ti]
        good_tp = ~np.isnan(row)
        if good_tp.sum() < 3:
            continue
        ax.plot(bin_centers[good_tp], row[good_tp],
                color=col, linewidth=0.6, linestyle=ls,
                alpha=0.25, zorder=2)
        # Label at the last valid point
        last_idx = np.where(good_tp)[0][-1]
        ax.text(bin_centers[last_idx] + 0.5, row[last_idx],
                TP_LABELS[ti], fontsize=5.5, color=col,
                alpha=0.55, va="center", zorder=3)

    # Mean line on top
    n_valid = np.sum(~np.isnan(mat), axis=0)
    mean    = np.nanmean(mat, axis=0)
    good    = n_valid >= 3
    x       = bin_centers[good]
    m       = mean[good]

    ax.plot(x, m, color=col, linewidth=2.2, linestyle=ls, label=lbl, zorder=4)

# Reference lines for drowsiness thresholds
ax.axhline(8,  color="#999999", linewidth=0.9, linestyle="--", zorder=1)
ax.axhline(15, color="#cc4444", linewidth=0.9, linestyle="--", zorder=1)
ax.text(101, 8,  " mild\ndrowsiness", fontsize=7.5, color="#777777",
        va="center", clip_on=False)
ax.text(101, 15, " significant\ndrowsiness", fontsize=7.5, color="#cc4444",
        va="center", clip_on=False)

ax.set_xlabel("Elapsed time in driving section (min)", fontsize=11)
ax.set_ylabel("PERCLOS — % time eye ≥80% closed", fontsize=11)
ax.set_xlim(0, MAX_MIN)
ax.set_ylim(0, 30)
ax.set_xticks(np.arange(0, MAX_MIN + 1, 10))
ax.yaxis.grid(True, alpha=0.25, linestyle="--")
ax.set_axisbelow(True)
ax.tick_params(labelsize=9)

ax.legend(loc="upper right", fontsize=9.5, framealpha=0.85,
          ncol=2, title="Condition", title_fontsize=9.5)

note = (f"PERCLOS P80: threshold = {int(CLOSE_FRAC*100)}% of {OPEN_PCT}th pct eyelid opening (per session)  |  "
        f"{BIN_MIN}-min bins  |  mean across n=9 TPs (TP4 excluded: bad tracking)")
fig.text(0.5, -0.04, note, ha="center", fontsize=8, color="#555555")

plt.tight_layout()
out = os.path.join(out_dir, "perclos_over_route.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out}")
