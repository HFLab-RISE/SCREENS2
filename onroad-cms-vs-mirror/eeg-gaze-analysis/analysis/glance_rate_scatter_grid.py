"""
Glance rate — two 2x5 grid figures for TP1-TP10.

Outputs (saved to All TPs/Bar Charts/Glance rate/scatters/):
  rate_bar_grid.png        — 2x5 grid of bar charts, one per TP,
                             bar height = glances/min per condition.
  cumulative_count_grid.png — 2x5 grid of cumulative glance count vs.
                              route distance, one per TP, colour-coded
                              by condition (slope = local glance rate).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Bar Charts",
                          "Glance rate", "scatters")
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
GAP_FILL_MS = 75   # bridge No-AoI interruptions shorter than this
BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]


# ── Helpers ───────────────────────────────────────────────────────────────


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


def drive_duration_min(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 60000.0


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


def get_glance_distances(aoi_vals, timestamps, cum_km):
    """Return sorted array of route distances (km) at each glance start."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return np.array([])
    chg    = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    dists  = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        if ts[l] - ts[f] >= MIN_GAZE_MS:
            dists.append(cum_km[f])
    return np.sort(dists)


# ── Load all data ─────────────────────────────────────────────────────────

rate_data  = {}   # (tp, cond, drv) -> glances/min
count_data = {}   # (tp, cond, drv) -> absolute glance count (int)
cum_data   = {}   # (tp, cond, drv) -> sorted array of glance distances (km)

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            rate_data[(tp, cond, drv)] = np.nan
            cum_data[(tp, cond, drv)]  = np.array([])
            continue
        df      = pd.read_csv(fpath, low_memory=False)
        dur_min = drive_duration_min(df)
        mask    = drive_section_mask(df)
        df_d    = df.loc[mask].reset_index(drop=True)
        ckm     = cumulative_distance_km(df_d)
        aoi_filled = fill_short_gaps(df_d[AOI_COL].values, df_d["Timestamp"].values)
        dists   = get_glance_distances(aoi_filled,
                                       df_d["Timestamp"].values, ckm)
        n = len(dists)
        rate_data[(tp, cond, drv)]  = n / dur_min if dur_min > 0 else np.nan
        count_data[(tp, cond, drv)] = n
        cum_data[(tp, cond, drv)]   = dists


# ── Shared legend ─────────────────────────────────────────────────────────

legend_patches = [mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k])
                  for k in BAR_KEYS]

x_pos     = np.arange(len(BAR_KEYS))
bar_width = 0.6

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 0 — Glance rate bar charts (2x5 grid)  — glances / min
# ══════════════════════════════════════════════════════════════════════════

fig0, axes0 = plt.subplots(2, 5, figsize=(24, 9), sharey=True)
fig0.suptitle(
    "Mirror glance rate per participant (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=14, y=1.01
)

all_rates    = [rate_data[(tp, c, d)] for tp in TP_LABELS
                for c, d in BAR_KEYS if not np.isnan(rate_data[(tp, c, d)])]
rate_offset  = max(all_rates) * 0.015 if all_rates else 0.1

for idx, tp in enumerate(TP_LABELS):
    ax      = axes0[idx // 5][idx % 5]
    heights = np.array([rate_data[(tp, c, d)] for c, d in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]
    h_plot  = np.where(np.isnan(heights), 0, heights)

    ax.bar(x_pos, h_plot, width=bar_width, color=colors,
           alpha=0.85, edgecolor="white", linewidth=0.6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance rate (glances/min)", fontsize=9)

plt.tight_layout()
fig0.subplots_adjust(bottom=0.12)

for idx, tp in enumerate(TP_LABELS):
    ax = axes0[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = rate_data[(tp, cond, drv)]
        if not np.isnan(h):
            ax.text(xi, h + rate_offset, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6, color="#333333")

fig0.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))
out0 = os.path.join(out_dir, "rate_bar_grid.png")
fig0.savefig(out0, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out0}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Glance count bar charts (2x5 grid)
# ══════════════════════════════════════════════════════════════════════════

fig1, axes1 = plt.subplots(2, 5, figsize=(24, 9), sharey=True)
fig1.suptitle(
    "Mirror glance count per participant (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=14, y=1.01
)

all_counts = [count_data[(tp, c, d)] for tp in TP_LABELS for c, d in BAR_KEYS]
label_offset = max(all_counts) * 0.015 if all_counts else 1

for idx, tp in enumerate(TP_LABELS):
    ax      = axes1[idx // 5][idx % 5]
    heights = np.array([count_data[(tp, c, d)] for c, d in BAR_KEYS], dtype=float)
    colors  = [AOI_COLORS[k] for k in BAR_KEYS]

    ax.bar(x_pos, heights, width=bar_width, color=colors,
           alpha=0.85, edgecolor="white", linewidth=0.6)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["CMS\nD1", "CMS\nD2", "Mir\nD1", "Mir\nD2"], fontsize=7)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    if idx % 5 == 0:
        ax.set_ylabel("Glance count", fontsize=9)

plt.tight_layout()
fig1.subplots_adjust(bottom=0.12)

# Value labels after layout is finalised
for idx, tp in enumerate(TP_LABELS):
    ax = axes1[idx // 5][idx % 5]
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        h = count_data[(tp, cond, drv)]
        ax.text(xi, h + label_offset, str(h),
                ha="center", va="bottom", fontsize=6, color="#333333")

fig1.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))

out1 = os.path.join(out_dir, "count_bar_grid.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Glance event raster vs. route distance (2x5 grid)
# Each condition = one horizontal lane; each glance = a vertical tick mark.
# ══════════════════════════════════════════════════════════════════════════

fig2, axes2 = plt.subplots(2, 5, figsize=(28, 10))
fig2.suptitle(
    "Mirror glance events along route distance (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  each dot = one glance",
    fontsize=14, y=1.01
)

np.random.seed(1)

for idx, tp in enumerate(TP_LABELS):
    ax      = axes2[idx // 5][idx % 5]
    present = [k for k in BAR_KEYS if len(cum_data[(tp, k[0], k[1])]) > 0]

    if not present:
        ax.set_visible(False)
        continue

    for li, key in enumerate(BAR_KEYS):
        cond, drv = key
        col   = AOI_COLORS[key]
        dists = cum_data[(tp, cond, drv)]

        if len(dists) == 0:
            continue

        # Small vertical jitter so overlapping dots are visible
        jit = (np.random.rand(len(dists)) - 0.5) * 0.25
        ax.scatter(dists, np.full(len(dists), li) + jit,
                   color=col, s=4, alpha=0.5, linewidths=0, zorder=2)

        # n label at right margin
        ax.text(ax.get_xlim()[1] if ax.get_xlim()[1] > 0 else 1,
                li, f"n={len(dists)}",
                va="center", ha="left", fontsize=5.5, color=col)

    ax.set_yticks(range(len(BAR_KEYS)))
    ax.set_yticklabels([LABELS[k] for k in BAR_KEYS], fontsize=6.5)
    ax.set_ylim(-0.6, len(BAR_KEYS) - 0.4)
    ax.set_xlim(left=0)
    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.xaxis.grid(True, alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    if idx // 5 == 1:
        ax.set_xlabel("Route distance (km)", fontsize=8)

plt.tight_layout()
fig2.subplots_adjust(bottom=0.12)
fig2.legend(handles=legend_patches, loc="lower center", ncol=4,
            fontsize=9, frameon=False, title="Condition",
            title_fontsize=9, bbox_to_anchor=(0.5, 0.01))

out2 = os.path.join(out_dir, "glance_raster_grid.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")
