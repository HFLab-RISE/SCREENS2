"""
Stacked bar chart — mirror glance rate (glances / min) per participant (TP1-10).
Drive section only, longer standstill periods EXCLUDED.

Standstill detection:
  - GPS "Position (1 min)" points loaded from tracking-report xlsx
  - Haversine distance computed between consecutive GPS points (1-min intervals)
  - If distance < STANDSTILL_M (100 m, ~< 6 km/h average) the entire 1-min
    window is flagged as standstill
  - ET rows whose WorldClock falls inside a standstill window are excluded
    from both glance counting and the duration denominator
  - Windows < STANDSTILL_M at the start/end of the drive are also excluded

A glance = consecutive run on ET_IntersectionObjectIndex >= 50 ms, mirror AOI only.
"""

import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL       = "ET_IntersectionObjectIndex"
MIN_GAZE_MS   = 50
STANDSTILL_M  = 100   # metres per 1-min GPS interval → < 6 km/h

MIRROR_VALS = {"Left (class 2)", "Right (class 2)", "Left (class 4)", "Right (class 4)"}
NO_AOI_VALS = {"No AoI", "NaN"}

AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",
    ("CMS",    "2"): "#E91E63",
    ("Mirror", "1"): "#FFAB40",
    ("Mirror", "2"): "#E65100",
}
COLOR_OTHER       = "#757575"
COLOR_OTHER_LIGHT = "#BDBDBD"

CONDITIONS = ["CMS", "Mirror"]
DRIVES     = ["1", "2"]
BAR_KEYS   = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS  = [f"TP{i}" for i in range(1, 11)]


# ── GPS helpers ───────────────────────────────────────────────────────────

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    p1, p2  = np.radians(lat1), np.radians(lat2)
    dp, dl  = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def find_gps_file(tp, cond):
    subdir = "CMS" if cond == "CMS" else "Optical"
    suffix = "CMS" if cond == "CMS" else "mirrors"
    for fmt in [f"{tp}_tracking-report_{suffix}.xlsx",
                f"{tp}_eeg_tracking-report_{suffix}.xlsx"]:
        p = os.path.join(base_dir, subdir, fmt)
        if os.path.exists(p):
            return p
    return None


def load_standstill_intervals(tp, cond, threshold_m=STANDSTILL_M):
    """
    Returns list of (t_start, t_end) naive datetime pairs that are standstill.
    Uses GPS Position (1 min) events from the tracking-report xlsx.
    """
    gps_path = find_gps_file(tp, cond)
    if gps_path is None:
        return []
    tmp = os.path.join(tempfile.gettempdir(),
                       f"nostop_gps_{tp}_{cond}.xlsx")
    shutil.copy2(gps_path, tmp)
    try:
        raw = pd.read_excel(tmp, sheet_name="Vehicle Events", header=0)
    except Exception:
        return []

    pos = raw[raw["Event"] == "Position (1 min)"].copy()
    if len(pos) < 2:
        return []

    pos["Time"] = pd.to_datetime(pos["Time"])
    ll = pos["Latitude/Longitude"].str.split(",", expand=True).astype(float)
    pos = pos.copy()
    pos["lat"] = ll[0].values
    pos["lon"] = ll[1].values
    pos = pos.sort_values("Time").reset_index(drop=True)

    intervals = []
    for i in range(len(pos) - 1):
        dist = haversine_m(pos.at[i,   "lat"], pos.at[i,   "lon"],
                           pos.at[i+1, "lat"], pos.at[i+1, "lon"])
        if dist < threshold_m:
            intervals.append((pos.at[i, "Time"].to_pydatetime(),
                               pos.at[i+1, "Time"].to_pydatetime()))
    return intervals


def is_standstill(wc_series, intervals):
    """Return boolean Series: True where WorldClock falls in a standstill interval."""
    wc = pd.to_datetime(wc_series, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    mask = pd.Series(False, index=wc_series.index)
    for t0, t1 in intervals:
        mask |= (wc >= t0) & (wc <= t1)
    return mask


# ── Drive / glance helpers ────────────────────────────────────────────────

def drive_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def count_glances(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0, 0
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n):
        chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    nm = no = 0
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() in NO_AOI_VALS:
            continue
        if ts[l] - ts[f] < min_ms:
            continue
        if str(v).strip() in MIRROR_VALS:
            nm += 1
        else:
            no += 1
    return nm, no


# ── Accumulate per TP × condition × drive ─────────────────────────────────

mirror_rate  = {}
other_rate   = {}
pct_removed  = {}   # % of drive rows removed as standstill (for diagnostics)

for tp in TP_LABELS:
    # Load standstill intervals once per (tp, cond) — same GPS file for D1+D2
    ss_intervals = {cond: load_standstill_intervals(tp, cond)
                    for cond in CONDITIONS}

    for cond in CONDITIONS:
        ivs = ss_intervals[cond]
        for drv in DRIVES:
            key   = (tp, cond, drv)
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                mirror_rate[key] = 0.0
                other_rate[key]  = 0.0
                pct_removed[key] = 0.0
                continue

            df       = pd.read_csv(fpath, low_memory=False)
            drive_m  = drive_section_mask(df)
            df_drive = df.loc[drive_m].copy()

            # Flag standstill rows
            still   = is_standstill(df_drive["WorldClock"], ivs)
            n_total = len(df_drive)
            n_still = still.sum()
            pct_removed[key] = 100 * n_still / n_total if n_total > 0 else 0.0

            df_moving = df_drive.loc[~still].reset_index(drop=True)

            # Duration = moving rows only (Timestamp in ms → minutes)
            dur_min = (df_moving["Timestamp"].max() -
                       df_moving["Timestamp"].min()) / 1000.0 / 60.0 \
                      if len(df_moving) > 1 else 0.0

            nm, no = count_glances(df_moving[AOI_COL].values,
                                   df_moving["Timestamp"].values)
            mirror_rate[key] = nm / dur_min if dur_min > 0 else 0.0
            other_rate[key]  = no / dur_min if dur_min > 0 else 0.0

    row = "  ".join(
        f"{cond} D{drv}: {mirror_rate[(tp,cond,drv)]:.1f}gl/min "
        f"(-{pct_removed[(tp,cond,drv)]:.0f}%)"
        for cond in CONDITIONS for drv in DRIVES
    )
    print(f"{tp}  {row}")


# ── Bar positions ──────────────────────────────────────────────────────────

n_tp      = len(TP_LABELS)
bar_w     = 0.20
inner_gap = 0.03
outer_gap = 0.12
inter_grp = 0.28
group_w   = 4 * bar_w + 2 * inner_gap + outer_gap

x_positions = {}
for xi in range(n_tp):
    x0 = xi * (group_w + inter_grp)
    x_positions[(xi, "CMS",    "1")] = x0
    x_positions[(xi, "CMS",    "2")] = x0 + bar_w + inner_gap
    x_positions[(xi, "Mirror", "1")] = x0 + 2 * bar_w + inner_gap + outer_gap
    x_positions[(xi, "Mirror", "2")] = x0 + 3 * bar_w + 2 * inner_gap + outer_gap

x_tick = np.array([
    (x_positions[(xi, "CMS", "1")] + x_positions[(xi, "Mirror", "2")]) / 2
    for xi in range(n_tp)
])


# ── Plot ───────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(24, 6))

for xi, tp in enumerate(TP_LABELS):
    for cond, drv in BAR_KEYS:
        key = (tp, cond, drv)
        xp  = x_positions[(xi, cond, drv)]
        rm  = mirror_rate[key]
        ro  = other_rate[key]
        mc  = AOI_COLORS[(cond, drv)]
        oc  = COLOR_OTHER if drv == "2" else COLOR_OTHER_LIGHT

        ax.bar(xp, rm, bottom=0,  color=mc, width=bar_w,
               edgecolor="white", linewidth=0.4)
        ax.bar(xp, ro, bottom=rm, color=oc, width=bar_w,
               edgecolor="white", linewidth=0.4)

        if rm >= 0.5:
            ax.text(xp, rm / 2, f"{rm:.1f}",
                    ha="center", va="center",
                    fontsize=5.5, color="white", fontweight="bold")
        if ro >= 0.5:
            ax.text(xp, rm + ro / 2, f"{ro:.1f}",
                    ha="center", va="center",
                    fontsize=5.5, color="white", fontweight="bold")

        # % removed annotation below bar
        ax.text(xp, -0.45, f"-{pct_removed[key]:.0f}%",
                ha="center", va="top", fontsize=4.5, color="#999999")


# ── Decoration ────────────────────────────────────────────────────────────

ax.set_xticks(x_tick)
ax.set_xticklabels(TP_LABELS, fontsize=9)

for xi in range(n_tp):
    for cond, drv in BAR_KEYS:
        ax.text(x_positions[(xi, cond, drv)], -0.9,
                f"D{drv}", ha="center", va="top", fontsize=5.5, color="#444444")
    ax.text((x_positions[(xi, "CMS",    "1")] + x_positions[(xi, "CMS",    "2")]) / 2,
            -1.4, "CMS",    ha="center", va="top", fontsize=6, color="#222222")
    ax.text((x_positions[(xi, "Mirror", "1")] + x_positions[(xi, "Mirror", "2")]) / 2,
            -1.4, "Mirror", ha="center", va="top", fontsize=6, color="#222222")

ax.set_ylabel("Glances / min  (moving sections only)", fontsize=11)
ax.set_title(
    f"Glance rate per participant — Drive section, standstill excluded (< {STANDSTILL_M} m / min GPS interval)\n"
    f"ET_IntersectionObjectIndex  |  min glance 50 ms  |  % below bars = rows removed",
    fontsize=11, pad=10
)
ax.yaxis.grid(True, alpha=0.25, linestyle="--")
ax.set_axisbelow(True)

for xi in range(n_tp - 1):
    mid = (x_positions[(xi, "Mirror", "2")] + x_positions[(xi + 1, "CMS", "1")]) / 2
    ax.axvline(x=mid, color="#cccccc", linewidth=0.8, linestyle="--", zorder=0)

legend_handles = [
    mpatches.Patch(color=AOI_COLORS[("CMS",    "1")], label="CMS AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("CMS",    "2")], label="CMS AoI (D2)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "1")], label="Mirror AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "2")], label="Mirror AoI (D2)"),
    mpatches.Patch(color=COLOR_OTHER_LIGHT,            label="Other AoI:s (D1)"),
    mpatches.Patch(color=COLOR_OTHER,                  label="Other AoI:s (D2)"),
]
ax.legend(handles=legend_handles[::-1], loc="upper right",
          framealpha=0.9, fontsize=8, title="Gaze category", title_fontsize=8)

plt.tight_layout()
out_path = os.path.join(out_dir, "gaze_glance_rate_stacked_nostop.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
