"""
Glance duration scatter plots — two separate 2x5 grid figures for TP1-TP10.

Outputs (saved to All TPs/Bar Charts/Glance durations/scatters/):
  strip_grid.png     — 2x5 grid of strip plots (left panel), one subplot per TP.
  distance_grid.png  — 2x5 grid of distance scatter plots (right panel), one subplot per TP.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines   as mlines

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts",
                          "Glance durations", "scatters")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 100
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

TP_LABELS = [f"TP{i}" for i in range(1, 11)]
BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]


# ── Helpers ───────────────────────────────────────────────────────────────


GAP_FILL_MS = 75   # bridge No-AoI interruptions shorter than this

def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    """Bridge No AoI/NaN runs <= max_gap_ms flanked by the same mirror AOI."""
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
            if gap_dur <= max_gap_ms and prev_v in MIRROR_VALS and next_v == prev_v:
                vals[i:j] = prev_v
            i = j
        else:
            i += 1
    return vals

def drive_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def haversine_m(lat1, lon1, lat2, lon2):
    R  = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def cumulative_distance_km(df_drive):
    lat = df_drive["Latitude"].values.astype(float)
    lon = df_drive["Longitude"].values.astype(float)
    n   = len(lat)
    step_m = np.zeros(n)
    for i in range(1, n):
        if np.isnan(lat[i]) or np.isnan(lat[i - 1]):
            step_m[i] = 0.0
        else:
            step_m[i] = haversine_m(lat[i - 1], lon[i - 1], lat[i], lon[i])
    return np.cumsum(step_m) / 1000.0


def get_glances(aoi_vals, timestamps, cum_km):
    """Return list of (dist_km, duration_ms) for mirror glances >= MIN_GAZE_MS."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    changes    = np.empty(n, dtype=bool); changes[0] = True
    for k in range(1, n): changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    result = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= MIN_GAZE_MS:
            result.append((cum_km[f], dur))
    return result


# ── Load all data upfront ─────────────────────────────────────────────────

np.random.seed(0)
all_data = {}   # tp -> {(cond, drv): [(dist_km, dur_ms), ...]}

for tp in TP_LABELS:
    all_data[tp] = {}
    for cond, drv in BAR_KEYS:
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = drive_section_mask(df)
        df_d = df.loc[mask].reset_index(drop=True)
        if len(df_d) == 0:
            continue
        ckm = cumulative_distance_km(df_d)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        gls = get_glances(aoi_filled, df_d["Timestamp"].values, ckm)
        if gls:
            all_data[tp][(cond, drv)] = gls


# ── Shared legend elements ────────────────────────────────────────────────

legend_patches = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k])
                  for k in BAR_KEYS]
mean_line = mlines.Line2D([], [], color="black", lw=2.0,  label="Mean")
med_line  = mlines.Line2D([], [], color="black", lw=1.2,
                           linestyle="--", label="Median")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Strip plots (2x5 grid)
# ══════════════════════════════════════════════════════════════════════════

fig1, axes1 = plt.subplots(2, 5, figsize=(24, 10))
fig1.suptitle(
    "Individual mirror glance durations — strip plots  (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=14, y=1.01
)

for idx, tp in enumerate(TP_LABELS):
    ax = axes1[idx // 5][idx % 5]
    tp_data = all_data[tp]
    present = [k for k in BAR_KEYS if k in tp_data]

    if not present:
        ax.set_visible(False)
        continue

    for xi, key in enumerate(present):
        durs = [d for _, d in tp_data[key]]
        col  = AOI_COLORS[key]
        jit  = (np.random.rand(len(durs)) - 0.5) * 0.35

        ax.scatter(xi + jit, durs,
                   color=col, s=3, alpha=0.45, zorder=2, linewidths=0)

        mn = np.mean(durs)
        md = np.median(durs)
        ax.plot([xi - 0.28, xi + 0.28], [mn, mn],
                color="black", lw=1.8, zorder=4)
        ax.plot([xi - 0.28, xi + 0.28], [md, md],
                color="black", lw=1.0, zorder=4, linestyle="--")

        ax.text(xi + 0.32, mn, f"{mn:.0f}ms",
                va="center", fontsize=6, color="#222222")
        ax.text(xi + 0.32, md, f"{md:.0f}(med)",
                va="center", fontsize=5.5, color="#555555")

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(
        [f"{LABELS[k]}\nn={len([d for _, d in tp_data[k]])}" for k in present],
        fontsize=7
    )
    ax.set_xlim(-0.6, len(present) - 0.2)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance duration (ms)", fontsize=9)

plt.tight_layout()
fig1.subplots_adjust(bottom=0.12)
fig1.legend(handles=legend_patches + [mean_line, med_line],
            loc="lower center", ncol=6, fontsize=9, frameon=False,
            title="Condition / marker", title_fontsize=9,
            bbox_to_anchor=(0.5, 0.01))
out1 = os.path.join(out_dir, "strip_grid.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Distance scatter plots (2x5 grid)
# ══════════════════════════════════════════════════════════════════════════

fig2, axes2 = plt.subplots(2, 5, figsize=(28, 10))
fig2.suptitle(
    "Mirror glance duration vs. route distance — scatter plots  (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  line = condition mean",
    fontsize=14, y=1.01
)

for idx, tp in enumerate(TP_LABELS):
    ax = axes2[idx // 5][idx % 5]
    tp_data = all_data[tp]
    present = [k for k in BAR_KEYS if k in tp_data]

    if not present:
        ax.set_visible(False)
        continue

    for key in present:
        col   = AOI_COLORS[key]
        lbl   = LABELS[key]
        data  = tp_data[key]
        dists = np.array([d   for d, _ in data])
        durs  = np.array([dur for _, dur in data])

        ax.scatter(dists, durs,
                   color=col, s=6, alpha=0.45, label=lbl,
                   linewidths=0, zorder=2)

        if len(durs) >= 1:
            mn = np.mean(durs)
            ax.axhline(mn, color=col, lw=1.8, alpha=0.9, zorder=3)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance duration (ms)", fontsize=9)
    if idx // 5 == 1:
        ax.set_xlabel("Distance (km)", fontsize=8)

plt.tight_layout()
fig2.subplots_adjust(bottom=0.12)
fig2.legend(handles=legend_patches,
            loc="lower center", ncol=4, fontsize=9, frameon=False,
            title="Condition", title_fontsize=9,
            bbox_to_anchor=(0.5, 0.01))
out2 = os.path.join(out_dir, "distance_grid.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
