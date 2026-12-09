"""
Individual mirror glance duration scatter — one figure per participant.
All TPs: TP1-TP10, TP99, TP100.

Two-panel figure per TP:
  LEFT  — Strip plot (jittered): up to 4 conditions (CMS D1, CMS D2,
           Mirror D1, Mirror D2), every dot = one glance, mean/median overlaid.
  RIGHT — Distance scatter: glance duration vs. cumulative route distance (km),
           with 30-glance rolling mean per condition.

Output: All TPs/Glance Duration Individual/<TP>_glance_duration_scatter.png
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
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Glance Duration Individual")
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

ALL_TPS   = [f"TP{i}" for i in range(1, 11)] + ["TP99", "TP100"]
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


# ── Main loop ─────────────────────────────────────────────────────────────

np.random.seed(0)

for tp in ALL_TPS:
    # ── Load available drives ─────────────────────────────────────────────
    glance_data = {}
    available   = []
    for cond, drv in BAR_KEYS:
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
        glance_data[(cond, drv)] = gls
        available.append((cond, drv))

    if not available:
        print(f"  {tp}: no data — skipping")
        continue

    present_keys = [k for k in BAR_KEYS if k in glance_data and glance_data[k]]
    n_bars       = len(present_keys)

    # ── Summary print ─────────────────────────────────────────────────────
    parts = []
    for k in present_keys:
        durs = [d for _, d in glance_data[k]]
        parts.append(f"{LABELS[k]}: n={len(durs)} mean={np.mean(durs):.0f}ms "
                     f"med={np.median(durs):.0f}ms")
    print(f"{tp}  " + "  ".join(parts))

    # ── Figure ────────────────────────────────────────────────────────────
    fig, (ax_strip, ax_dist) = plt.subplots(
        1, 2, figsize=(16, 6),
        gridspec_kw={"width_ratios": [1, 2.2]}
    )

    # ── LEFT: Strip plot ──────────────────────────────────────────────────
    for xi, key in enumerate(present_keys):
        durs = [d for _, d in glance_data[key]]
        col  = AOI_COLORS[key]
        jit  = (np.random.rand(len(durs)) - 0.5) * 0.35

        ax_strip.scatter(xi + jit, durs,
                         color=col, s=4, alpha=0.45, zorder=2, linewidths=0)

        mn = np.mean(durs)
        md = np.median(durs)
        ax_strip.plot([xi - 0.28, xi + 0.28], [mn, mn],
                      color="black", lw=2.0, zorder=4)
        ax_strip.plot([xi - 0.28, xi + 0.28], [md, md],
                      color="black", lw=1.2, zorder=4, linestyle="--")

        ax_strip.text(xi + 0.31, mn, f"{mn:.0f}ms",
                      va="center", fontsize=7, color="#222222")
        ax_strip.text(xi + 0.31, md, f"{md:.0f} (med)",
                      va="center", fontsize=6.5, color="#555555")

    ax_strip.set_xticks(range(n_bars))
    ax_strip.set_xticklabels(
        [f"{LABELS[k]}\nn={len([d for _, d in glance_data[k]])}"
         for k in present_keys],
        fontsize=10
    )
    ax_strip.set_xlim(-0.6, n_bars - 0.2)
    ax_strip.set_ylabel("Glance duration (ms)", fontsize=11)
    ax_strip.set_title(f"{tp} — individual glance durations\n(strip plot, ≥ 50 ms)",
                       fontsize=11)
    ax_strip.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax_strip.set_axisbelow(True)
    ax_strip.set_ylim(bottom=0)

    mean_line = mlines.Line2D([], [], color="black", lw=2.0,  label="Mean")
    med_line  = mlines.Line2D([], [], color="black", lw=1.2,
                              linestyle="--", label="Median")
    ax_strip.legend(handles=[mean_line, med_line], fontsize=8, loc="upper right")

    # ── RIGHT: Distance scatter ───────────────────────────────────────────
    for key in present_keys:
        col  = AOI_COLORS[key]
        lbl  = LABELS[key]
        data = glance_data[key]
        dists = np.array([d   for d, _ in data])
        durs  = np.array([dur for _, dur in data])

        ax_dist.scatter(dists, durs,
                        color=col, s=12, alpha=0.55, label=lbl,
                        linewidths=0, zorder=2)

        if len(durs) >= 30:
            idx  = np.argsort(dists)
            roll = pd.Series(durs[idx]).rolling(30, center=True,
                                                min_periods=10).mean().values
            ax_dist.plot(dists[idx], roll, color=col, lw=1.8,
                         alpha=0.85, zorder=3)

    ax_dist.set_xlabel("Cumulative route distance (km)", fontsize=11)
    ax_dist.set_ylabel("Glance duration (ms)", fontsize=11)
    ax_dist.set_title(f"{tp} — glance duration vs. route distance\n"
                      "(dots = glances, line = 30-glance rolling mean)",
                      fontsize=11)
    ax_dist.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax_dist.set_axisbelow(True)
    ax_dist.set_ylim(bottom=0)

    legend_patches = [
        mpatches.Patch(color=AOI_COLORS[k], label=LABELS[k])
        for k in present_keys
    ]
    ax_dist.legend(handles=legend_patches, fontsize=9, loc="upper right",
                   framealpha=0.9, title="Condition", title_fontsize=9)

    # ── Save ─────────────────────────────────────────────────────────────
    fig.suptitle(
        f"{tp} — Mirror glance duration  |  ET_IntersectionObjectIndex  |  min 50 ms",
        fontsize=12, y=1.01
    )
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{tp}_glance_duration_scatter.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.basename(out_path)}")

print(f"\nAll done. Output folder: {out_dir}")
