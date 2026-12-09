"""
Combined glance duration scatter — TP1-10 coloured by participant (not pooled).

Unlike the pooled version, each glance dot retains its participant identity
via colour (TP1–TP10 mapped to tab10 palette).

Two-panel figure
  LEFT  — Strip plot: all individual glances (TP1-10) per condition/drive,
           dots coloured by participant.
           Black solid = mean; black dashed = median (across ALL glances).
           n = total glances per condition shown below x-tick.

  RIGHT — 2×2 grid of distance panels, one per condition (CMS D1/D2,
           Mirror D1/D2).  Dots = individual glances (TP-coloured, faint).
           Lines = per-TP 30-glance rolling mean (TP-coloured, solid).
           X = cumulative route distance (km).  Shared y-axis.

Output: All TPs/Glance Duration Individual/TP1-10_combined_glance_by_tp.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines   as mlines
import matplotlib.patches as mpatches
import matplotlib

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

TP_LABELS = [f"TP{i}" for i in range(1, 11)]
BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
Y_CAP_MS  = 1500
ROLL_WIN  = 30    # glances for rolling mean in distance panels

# TP colour palette (tab10 — 10 maximally distinct colours)
_cmap     = matplotlib.colormaps["tab10"]
TP_COLORS = {tp: _cmap(i) for i, tp in enumerate(TP_LABELS)}

# Distance-plot grid: condition → (row, col)
DIST_GRID = {
    ("CMS",    "1"): (0, 0),
    ("CMS",    "2"): (0, 1),
    ("Mirror", "1"): (1, 0),
    ("Mirror", "2"): (1, 1),
}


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
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a  = np.sin(dp / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def cumulative_distance_km(df_drive):
    lat    = df_drive["Latitude"].values.astype(float)
    lon    = df_drive["Longitude"].values.astype(float)
    n      = len(lat)
    step_m = np.zeros(n)
    for i in range(1, n):
        if not (np.isnan(lat[i]) or np.isnan(lat[i - 1])):
            step_m[i] = haversine_m(lat[i-1], lon[i-1], lat[i], lon[i])
    return np.cumsum(step_m) / 1000.0


def get_glances(aoi_vals, timestamps, cum_km):
    """Return list of (dist_km, duration_ms) for mirror glances >= MIN_GAZE_MS."""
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


# ── Collect data ──────────────────────────────────────────────────────────
#
# per_tp[(cond, drv)][tp] = (dists_sorted, durs_sorted)
# all_durs[(cond, drv)]   = flat list of durations (all TPs, for strip stats)

per_tp   = {k: {} for k in BAR_KEYS}
all_durs = {k: [] for k in BAR_KEYS}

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
        idx   = np.argsort(dists)
        per_tp[key][tp]   = (dists[idx], durs[idx])
        all_durs[key].extend(durs.tolist())


# ── Figure layout ─────────────────────────────────────────────────────────

np.random.seed(42)

fig = plt.figure(figsize=(22, 9), constrained_layout=False)
gs_outer = gridspec.GridSpec(
    1, 2, figure=fig,
    width_ratios=[1, 2.5], wspace=0.30,
    left=0.05, right=0.97, top=0.89, bottom=0.14,
)
gs_right = gridspec.GridSpecFromSubplotSpec(
    2, 2, subplot_spec=gs_outer[1],
    hspace=0.44, wspace=0.22,
)

ax_strip   = fig.add_subplot(gs_outer[0])
dist_axes  = [[fig.add_subplot(gs_right[r, c],
                               sharey=None)          # will link below
               for c in range(2)] for r in range(2)]

# Share y-axis across all distance panels
ref_ax = dist_axes[0][0]
for r in range(2):
    for c in range(2):
        if not (r == 0 and c == 0):
            dist_axes[r][c].sharey(ref_ax)


# ── LEFT: strip plot ──────────────────────────────────────────────────────

total_clipped = 0

for xi, key in enumerate(BAR_KEYS):
    all_d = np.array(all_durs[key])
    if len(all_d) == 0:
        continue

    n_clipped      = int((all_d > Y_CAP_MS).sum())
    total_clipped += n_clipped

    # Plot each TP's glances separately so colours match participant
    for tp in TP_LABELS:
        if tp not in per_tp[key]:
            continue
        _, durs_tp = per_tp[key][tp]
        col        = TP_COLORS[tp]
        jit        = (np.random.rand(len(durs_tp)) - 0.5) * 0.38
        durs_plot  = np.clip(durs_tp, 0, Y_CAP_MS)
        clipped    = durs_tp > Y_CAP_MS

        ax_strip.scatter(
            (xi + jit)[~clipped], durs_plot[~clipped],
            color=col, s=2, alpha=0.22, zorder=2, linewidths=0,
        )
        if clipped.any():
            ax_strip.scatter(
                (xi + jit)[clipped],
                np.full(clipped.sum(), Y_CAP_MS * 0.995),
                color=col, s=8, alpha=0.55, zorder=3,
                marker="v", linewidths=0,
            )

    # Mean / median lines use all uncapped data
    mn = np.mean(all_d)
    md = np.median(all_d)
    ax_strip.plot([xi - 0.30, xi + 0.30], [mn, mn],
                  color="black", lw=2.2, zorder=4)
    ax_strip.plot([xi - 0.30, xi + 0.30], [md, md],
                  color="black", lw=1.3, linestyle="--", zorder=4)
    ax_strip.text(xi + 0.33, min(mn, Y_CAP_MS - 20),
                  f"{mn:.0f}ms", va="center", fontsize=7.5, color="#111111")
    ax_strip.text(xi + 0.33, min(md, Y_CAP_MS - 60),
                  f"{md:.0f} (med)", va="center", fontsize=7, color="#444444")

ax_strip.set_xticks(range(4))
ax_strip.set_xticklabels(
    [f"{LABELS[k]}\nn={len(all_durs[k]):,}" for k in BAR_KEYS],
    fontsize=9.5,
)
ax_strip.set_xlim(-0.6, 3.9)
ax_strip.set_ylim(0, Y_CAP_MS)
ax_strip.set_ylabel("Glance duration (ms)", fontsize=11)
ax_strip.set_title(
    "TP1–10 individual glance durations\n"
    "(colour = participant, lines = mean / median)",
    fontsize=11,
)
ax_strip.yaxis.grid(True, alpha=0.25, linestyle="--")
ax_strip.set_axisbelow(True)

total_glances = sum(len(all_durs[k]) for k in BAR_KEYS)
ax_strip.text(
    0.5, 0.995,
    f"y-axis capped at {Y_CAP_MS} ms  "
    f"({total_clipped} glances, "
    f"{100 * total_clipped / total_glances:.1f}%, shown as \u25bc at cap)",
    transform=ax_strip.transAxes,
    ha="center", va="top", fontsize=7, color="#777777", style="italic",
)

mean_line = mlines.Line2D([], [], color="black", lw=2.2,  label="Mean")
med_line  = mlines.Line2D([], [], color="black", lw=1.3,
                          linestyle="--", label="Median")
ax_strip.legend(handles=[mean_line, med_line], fontsize=8.5, loc="upper right")


# ── RIGHT: 2×2 distance panels ────────────────────────────────────────────

for key in BAR_KEYS:
    r, c   = DIST_GRID[key]
    ax     = dist_axes[r][c]
    col_bg = AOI_COLORS[key]

    for tp in TP_LABELS:
        if tp not in per_tp[key]:
            continue
        dists, durs = per_tp[key][tp]
        tp_col      = TP_COLORS[tp]

        # Individual dots (capped)
        durs_plot = np.clip(durs, 0, Y_CAP_MS)
        ax.scatter(dists, durs_plot,
                   color=tp_col, s=3, alpha=0.18, zorder=2, linewidths=0)

        # Rolling mean line
        if len(durs) >= 10:
            roll = (pd.Series(durs)
                    .rolling(ROLL_WIN, center=True, min_periods=5)
                    .mean().values)
            roll = np.clip(roll, 0, Y_CAP_MS)
            ax.plot(dists, roll, color=tp_col, lw=1.4,
                    alpha=0.85, zorder=3)

    # Coloured title strip matching condition colour
    ax.set_title(LABELS[key], fontsize=10, fontweight="bold",
                 color="white",
                 bbox=dict(facecolor=col_bg, edgecolor="none",
                           boxstyle="round,pad=0.25"))
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, Y_CAP_MS)

    # x-label only on bottom row
    if r == 1:
        ax.set_xlabel("Cumulative route distance (km)", fontsize=9)
    # y-label only on left column
    if c == 0:
        ax.set_ylabel("Glance duration (ms)", fontsize=9)
    # hide y-tick labels on right column (shared axis)
    if c == 1:
        ax.tick_params(labelleft=False)

# Right-panel super-title
fig.text(
    0.635, 1.00,
    "Glance duration vs. route distance — per condition\n"
    "Dots = individual glances  |  Lines = 30-glance rolling mean per TP",
    ha="center", va="bottom", fontsize=10,
)


# ── Shared TP legend (bottom centre) ─────────────────────────────────────

tp_handles = [
    mpatches.Patch(color=TP_COLORS[tp], label=tp)
    for tp in TP_LABELS
]
fig.legend(
    handles=tp_handles,
    title="Participant",
    title_fontsize=9,
    fontsize=8.5,
    ncol=10,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.05),
    framealpha=0.9,
    handlelength=1.2,
)


# ── Save ─────────────────────────────────────────────────────────────────

fig.suptitle(
    "Mirror glance duration — TP1–10 by participant  |  "
    "ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms",
    fontsize=13, y=1.03,
)
out_path = os.path.join(out_dir, "TP1-10_combined_glance_by_tp.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
plt.close()
