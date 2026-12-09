"""
Stacked 100% bar chart — glance proportion per participant (TP1-10).
Drive section only (START_DRIVE -> END_DRIVE).
Four bars per TP: CMS D1, CMS D2, Mirror D1, Mirror D2.

Metric:  glance proportion = (glances to category) / (total detected glance events) * 100
Denominator = mirror + other AOI + No AoI glances  (all runs >= 50 ms)
A glance = consecutive run on same value >= 50 ms.

3 stacked categories (always sum to 100 %):
  1. Mirror AOI  -- Left/Right (class 2) + Left/Right (class 4)
                    CMS = pink family, Mirror = orange family; D1 light, D2 dark
  2. Other AoI:s -- everything else with a named AOI (instrument cluster, SID, ...)
  3. No AoI      -- runs >= 50 ms with no AOI detected (light grey)

Source column: ET_IntersectionObjectIndex  (non-estimated)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 50

MIRROR_VALS = {"Left (class 2)", "Right (class 2)", "Left (class 4)", "Right (class 4)"}
NO_AOI_VALS = {"No AoI", "NaN"}   # treated as a glance category now
COLOR_NO_AOI = "#CFD8DC"          # light blue-grey

AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",   # light pink   (D1)
    ("CMS",    "2"): "#E91E63",   # deep pink    (D2)
    ("Mirror", "1"): "#FFAB40",   # light orange (D1)
    ("Mirror", "2"): "#E65100",   # deep orange  (D2)
}
COLOR_OTHER       = "#757575"   # darker grey  (D2)
COLOR_OTHER_LIGHT = "#BDBDBD"   # lighter grey (D1)

CONDITIONS = ["CMS", "Mirror"]
DRIVES     = ["1", "2"]
BAR_KEYS   = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]


# ── Helpers ───────────────────────────────────────────────────────────────

def drive_section_mask(df):
    em         = df["EventMarker"].astype(str)
    start_rows = df[em.str.contains("START_DRIVE", na=False)]
    end_rows   = df[em.str.contains("END_DRIVE",   na=False)]
    if len(start_rows) == 0 or len(end_rows) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= start_rows["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= end_rows["Timestamp"].iloc[0])


def count_glances(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    """
    Count discrete glance events (consecutive runs >= min_ms).
    Returns (n_mirror, n_other, n_no_aoi).
    No AoI and NaN runs are counted together as n_no_aoi.
    """
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0, 0, 0

    changes    = np.empty(n, dtype=bool)
    changes[0] = True
    for k in range(1, n):
        changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)

    _, first_idx = np.unique(run_id, return_index=True)
    last_idx     = np.concatenate([first_idx[1:] - 1, [n - 1]])

    n_mirror = 0
    n_other  = 0
    n_no_aoi = 0
    for fi, li in zip(first_idx, last_idx):
        v = vals[fi]
        if ts[li] - ts[fi] < min_ms:
            continue
        s = str(v).strip() if not pd.isna(v) else "NaN"
        if s in NO_AOI_VALS:
            n_no_aoi += 1
        elif s in MIRROR_VALS:
            n_mirror += 1
        else:
            n_other += 1
    return n_mirror, n_other, n_no_aoi


# ── Accumulate per TP x condition x drive ─────────────────────────────────

TP_LABELS = [f"TP{i}" for i in range(1, 11)]

mirror_counts = {}
other_counts  = {}
no_aoi_counts = {}

for tp in TP_LABELS:
    for cond in CONDITIONS:
        for drv in DRIVES:
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                print(f"  WARNING: missing {os.path.basename(fpath)}")
                mirror_counts[(tp, cond, drv)] = 0
                other_counts[(tp, cond, drv)]  = 0
                no_aoi_counts[(tp, cond, drv)] = 0
                continue
            df       = pd.read_csv(fpath, low_memory=False)
            mask     = drive_section_mask(df)
            df_drive = df.loc[mask].reset_index(drop=True)
            nm, no, nn = count_glances(df_drive[AOI_COL].values,
                                       df_drive["Timestamp"].values)
            mirror_counts[(tp, cond, drv)] = nm
            other_counts[(tp, cond, drv)]  = no
            no_aoi_counts[(tp, cond, drv)] = nn

    row = "  ".join(
        f"{cond} D{drv}: {mirror_counts[(tp,cond,drv)]}m/"
        f"{other_counts[(tp,cond,drv)]}o/{no_aoi_counts[(tp,cond,drv)]}n"
        for cond in CONDITIONS for drv in DRIVES
    )
    print(f"{tp}  {row}")

# ── Compute proportions ────────────────────────────────────────────────────

mirror_pct = {}
other_pct  = {}
no_aoi_pct = {}
for tp in TP_LABELS:
    for cond in CONDITIONS:
        for drv in DRIVES:
            key   = (tp, cond, drv)
            total = mirror_counts[key] + other_counts[key] + no_aoi_counts[key]
            if total > 0:
                mirror_pct[key] = mirror_counts[key]  / total * 100
                other_pct[key]  = other_counts[key]   / total * 100
                no_aoi_pct[key] = no_aoi_counts[key]  / total * 100
            else:
                mirror_pct[key] = 0.0
                other_pct[key]  = 0.0
                no_aoi_pct[key] = 0.0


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
        key          = (tp, cond, drv)
        xp           = x_positions[(xi, cond, drv)]
        h_mirror     = mirror_pct[key]
        h_other      = other_pct[key]
        mirror_color = AOI_COLORS[(cond, drv)]
        other_color  = COLOR_OTHER if drv == "2" else COLOR_OTHER_LIGHT

        h_no_aoi     = no_aoi_pct[key]

        # Mirror AOI at bottom
        ax.bar(xp, h_mirror, bottom=0,                   color=mirror_color,
               width=bar_w, edgecolor="white", linewidth=0.4)
        # Other AoI:s in middle
        ax.bar(xp, h_other,  bottom=h_mirror,            color=other_color,
               width=bar_w, edgecolor="white", linewidth=0.4)
        # No AoI on top
        ax.bar(xp, h_no_aoi, bottom=h_mirror + h_other,  color=COLOR_NO_AOI,
               width=bar_w, edgecolor="white", linewidth=0.4)

        # Labels inside segments >= 5 %
        for h, b, c in [
            (h_mirror, 0,                   mirror_color),
            (h_other,  h_mirror,            other_color),
            (h_no_aoi, h_mirror + h_other,  COLOR_NO_AOI),
        ]:
            if h >= 5.0:
                txt_col = "#333333" if c == COLOR_NO_AOI else "white"
                ax.text(xp, b + h / 2, f"{h:.0f}%",
                        ha="center", va="center",
                        fontsize=5.5, color=txt_col, fontweight="bold")

        # Glance count annotation below each bar
        total_gl = mirror_counts[key] + other_counts[key] + no_aoi_counts[key]
        ax.text(xp, -3, f"n={total_gl}",
                ha="center", va="top", fontsize=4.5, color="#888888")


# ── Decoration ────────────────────────────────────────────────────────────

ax.set_xticks(x_tick)
ax.set_xticklabels(TP_LABELS, fontsize=9)

for xi in range(n_tp):
    for cond, drv in BAR_KEYS:
        xp = x_positions[(xi, cond, drv)]
        ax.text(xp, -8, f"D{drv}", ha="center", va="top",
                fontsize=5.5, color="#444444")
    x_cms_c = (x_positions[(xi, "CMS",    "1")] + x_positions[(xi, "CMS",    "2")]) / 2
    x_mir_c = (x_positions[(xi, "Mirror", "1")] + x_positions[(xi, "Mirror", "2")]) / 2
    ax.text(x_cms_c, -14, "CMS",    ha="center", va="top", fontsize=6, color="#222222")
    ax.text(x_mir_c, -14, "Mirror", ha="center", va="top", fontsize=6, color="#222222")

ax.set_ylabel("Glance proportion (% of all detected glances)", fontsize=11)
ax.set_title(
    "Mirror glance proportion per participant — Drive section (TP1-10)\n"
    "Denominator: all detected glance events (mirror + other + No AoI, >= 50 ms)  |  ET_IntersectionObjectIndex",
    fontsize=12, pad=10
)
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
ax.yaxis.grid(True, alpha=0.25, linestyle="--")
ax.set_axisbelow(True)

# Vertical dividers between TP groups
for xi in range(n_tp - 1):
    mid = (x_positions[(xi, "Mirror", "2")] + x_positions[(xi + 1, "CMS", "1")]) / 2
    ax.axvline(x=mid, color="#cccccc", linewidth=0.8, linestyle="--", zorder=0)

# Legend
legend_handles = [
    mpatches.Patch(color=AOI_COLORS[("CMS",    "1")], label="CMS AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("CMS",    "2")], label="CMS AoI (D2)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "1")], label="Mirror AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "2")], label="Mirror AoI (D2)"),
    mpatches.Patch(color=COLOR_OTHER_LIGHT,            label="Other AoI:s (D1)"),
    mpatches.Patch(color=COLOR_OTHER,                  label="Other AoI:s (D2)"),
    mpatches.Patch(color=COLOR_NO_AOI,                 label="No AoI"),
]
ax.legend(handles=legend_handles[::-1],
          loc="upper right", framealpha=0.9, fontsize=8,
          title="Gaze category", title_fontsize=8)

plt.tight_layout()
out_path = os.path.join(out_dir, "gaze_glance_proportion_stacked.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
