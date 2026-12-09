"""
Combined glance duration scatter — TP1-10 pooled.

Two-panel figure:
  LEFT  — Strip plot: all individual glances (TP1-10 pooled) per condition/drive.
           Dots = individual glances; solid line = mean; dashed = median.
           n = total glances across all TPs shown below axis.

  RIGHT — Distance plot: per-TP rolling mean lines (faint) + group mean ± SE
           band (bold) per condition. X = cumulative route distance (km).
           Distance binned at 2 km for the group average.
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
out_dir    = os.path.join(base_dir, "All TPs", "Glance Duration Individual")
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

TP_LABELS   = [f"TP{i}" for i in range(1, 11)]
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
DIST_BIN_KM = 2.0     # bin width for group mean on distance axis
Y_CAP_MS    = 1500    # clip y-axis; annotate clipped count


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
        if not (np.isnan(lat[i]) or np.isnan(lat[i - 1])):
            step_m[i] = haversine_m(lat[i-1], lon[i-1], lat[i], lon[i])
    return np.cumsum(step_m) / 1000.0


def get_glances(aoi_vals, timestamps, cum_km):
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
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


# ── Collect data: pooled glances + per-TP rolling means ───────────────────

# pooled_durs[(cond, drv)]           = list of all durations (all TPs)
# per_tp_data[(cond, drv)][tp]       = (dist_array, dur_array) sorted by dist
pooled_durs  = {k: [] for k in BAR_KEYS}
per_tp_data  = {k: {} for k in BAR_KEYS}

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = drive_section_mask(df)
        df_d = df.loc[mask].reset_index(drop=True)
        if len(df_d) == 0:
            continue
        ckm  = cumulative_distance_km(df_d)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        gls  = get_glances(aoi_filled, df_d["Timestamp"].values, ckm)
        if not gls:
            continue
        dists = np.array([d   for d, _ in gls])
        durs  = np.array([dur for _, dur in gls])
        pooled_durs[key].extend(durs.tolist())
        idx   = np.argsort(dists)
        per_tp_data[key][tp] = (dists[idx], durs[idx])


# ── Build group mean ± SE in distance bins ────────────────────────────────

def binned_group_stats(per_tp, bin_km=DIST_BIN_KM):
    """
    For each 2-km bin, get the per-TP mean (from 30-glance rolling mean
    interpolated to bin centres), then compute group mean ± SE.
    Returns (bin_centres, group_mean, group_se).
    """
    # find max distance across all TPs
    max_d = max(dists[-1] for dists, _ in per_tp.values()) if per_tp else 0
    if max_d == 0:
        return np.array([]), np.array([]), np.array([])

    edges   = np.arange(0, max_d + bin_km, bin_km)
    centres = (edges[:-1] + edges[1:]) / 2
    n_bins  = len(centres)

    tp_vals = []   # list of arrays (one per TP, length n_bins, NaN where no data)
    for tp, (dists, durs) in per_tp.items():
        if len(durs) < 5:
            continue
        # compute rolling mean (window=30) as function of distance
        roll = pd.Series(durs).rolling(30, center=True, min_periods=5).mean().values
        # interpolate onto bin centres (only within TP's distance range)
        interp = np.interp(centres, dists, roll,
                           left=np.nan, right=np.nan)
        tp_vals.append(interp)

    if not tp_vals:
        return centres, np.full(n_bins, np.nan), np.full(n_bins, np.nan)

    mat   = np.vstack(tp_vals)                      # shape (n_TPs, n_bins)
    gmean = np.nanmean(mat, axis=0)
    count = np.sum(~np.isnan(mat), axis=0)
    gse   = np.where(count > 1,
                     np.nanstd(mat, axis=0, ddof=1) / np.sqrt(count),
                     0.0)
    # mask bins with fewer than 3 TPs contributing
    gmean[count < 3] = np.nan
    gse[count < 3]   = np.nan
    return centres, gmean, gse


# ── Figure ────────────────────────────────────────────────────────────────

np.random.seed(42)
fig, (ax_strip, ax_dist) = plt.subplots(
    1, 2, figsize=(18, 6),
    gridspec_kw={"width_ratios": [1, 2.4]}
)

# ── LEFT: Pooled strip plot ────────────────────────────────────────────────

total_clipped = 0   # count across all conditions for annotation

for xi, key in enumerate(BAR_KEYS):
    durs = np.array(pooled_durs[key])
    col  = AOI_COLORS[key]
    if len(durs) == 0:
        continue

    n_clipped = int((durs > Y_CAP_MS).sum())
    total_clipped += n_clipped

    # Clamp dots to Y_CAP_MS for display (clipped dots shown as triangles at cap)
    durs_plot = np.clip(durs, 0, Y_CAP_MS)
    clipped_mask = durs > Y_CAP_MS

    jit = (np.random.rand(len(durs)) - 0.5) * 0.38

    # Normal dots
    ax_strip.scatter((xi + jit)[~clipped_mask], durs_plot[~clipped_mask],
                     color=col, s=2, alpha=0.18, zorder=2, linewidths=0)
    # Clipped dots — small downward triangle at the cap line
    if clipped_mask.any():
        ax_strip.scatter((xi + jit)[clipped_mask],
                         np.full(clipped_mask.sum(), Y_CAP_MS * 0.995),
                         color=col, s=8, alpha=0.55, zorder=3,
                         marker="v", linewidths=0)

    mn = np.mean(durs)   # stats on real (uncapped) values
    md = np.median(durs)
    ax_strip.plot([xi - 0.30, xi + 0.30], [mn, mn],
                  color="black", lw=2.2, zorder=4)
    ax_strip.plot([xi - 0.30, xi + 0.30], [md, md],
                  color="black", lw=1.3, zorder=4, linestyle="--")

    ax_strip.text(xi + 0.33, min(mn, Y_CAP_MS - 20), f"{mn:.0f}ms",
                  va="center", fontsize=7.5, color="#111111")
    ax_strip.text(xi + 0.33, min(md, Y_CAP_MS - 60), f"{md:.0f} (med)",
                  va="center", fontsize=7, color="#444444")

# Two-line tick labels: condition name + n= count
ax_strip.set_xticks(range(4))
ax_strip.set_xticklabels(
    [f"{LABELS[k]}\nn={len(pooled_durs[k]):,}" for k in BAR_KEYS],
    fontsize=9.5
)
ax_strip.set_xlim(-0.6, 3.9)
ax_strip.set_ylabel("Glance duration (ms)", fontsize=11)
ax_strip.set_title("TP1–10 pooled — individual glance durations\n"
                   "(each dot = 1 glance; lines = mean / median)",
                   fontsize=11)
ax_strip.yaxis.grid(True, alpha=0.25, linestyle="--")
ax_strip.set_axisbelow(True)
ax_strip.set_ylim(0, Y_CAP_MS)

# Clipping note inside top of plot
ax_strip.text(0.5, 0.995,
              f"y-axis capped at {Y_CAP_MS} ms  "
              f"({total_clipped} glances, "
              f"{100*total_clipped/sum(len(pooled_durs[k]) for k in BAR_KEYS):.1f}%, "
              f"shown as \u25bc at cap)",
              transform=ax_strip.transAxes,
              ha="center", va="top", fontsize=7, color="#777777",
              style="italic")

mean_line = mlines.Line2D([], [], color="black", lw=2.2,  label="Mean")
med_line  = mlines.Line2D([], [], color="black", lw=1.3,
                          linestyle="--", label="Median")
ax_strip.legend(handles=[mean_line, med_line], fontsize=8.5, loc="upper right")

# ── RIGHT: Distance scatter ────────────────────────────────────────────────

for key in BAR_KEYS:
    col  = AOI_COLORS[key]
    lbl  = LABELS[key]

    # Faint per-TP rolling mean lines
    for tp, (dists, durs) in per_tp_data[key].items():
        if len(durs) < 10:
            continue
        roll = pd.Series(durs).rolling(30, center=True,
                                       min_periods=5).mean().values
        ax_dist.plot(dists, roll, color=col, lw=0.8,
                     alpha=0.22, zorder=2)

    # Bold group mean ± SE band
    centres, gmean, gse = binned_group_stats(per_tp_data[key])
    valid = ~np.isnan(gmean)
    if valid.any():
        ax_dist.plot(centres[valid], gmean[valid],
                     color=col, lw=2.5, zorder=4, label=lbl)
        ax_dist.fill_between(centres[valid],
                             gmean[valid] - gse[valid],
                             gmean[valid] + gse[valid],
                             color=col, alpha=0.20, zorder=3)

ax_dist.set_xlabel("Cumulative route distance (km)", fontsize=11)
ax_dist.set_ylabel("Glance duration (ms)", fontsize=11)
ax_dist.set_title("TP1–10 — glance duration vs. route distance\n"
                  "Faint lines = per-TP rolling mean (30 glances)  |  "
                  "Bold + band = group mean ± SE",
                  fontsize=11)
ax_dist.yaxis.grid(True, alpha=0.25, linestyle="--")
ax_dist.set_axisbelow(True)
ax_dist.set_ylim(0, Y_CAP_MS)

legend_patches = [
    mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k]) for k in BAR_KEYS
]
ax_dist.legend(handles=legend_patches, fontsize=9, loc="upper right",
               framealpha=0.9, title="Condition", title_fontsize=9)

# ── Save ──────────────────────────────────────────────────────────────────

fig.suptitle(
    "Mirror glance duration — TP1–10 combined  |  "
    "ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=13, y=1.01
)
plt.tight_layout()
out_path = os.path.join(out_dir, "TP1-10_combined_glance_duration_scatter.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close()
