"""
Stacked 100% bar chart of gaze distribution per participant (TP1-10).
Drive section only (START_DRIVE -> END_DRIVE).
Four bars per TP: CMS D1, CMS D2, Mirror D1, Mirror D2.
3 categories (NaN folded into No AoI):
  1. Mirror AOI  -- Left/Right (class 2) + Left/Right (class 4), runs >= 50 ms only
                    CMS = pink family, Mirror = orange family; D1 dark, D2 light
  2. Other AoI:s -- Instrument cluster, SID, Buttons, Class 5, Class 6, ... (darker grey)
  3. No AoI      -- valid tracking not on any AOI + NaN + sub-50ms runs (light grey)

Source column: ET_IntersectionObjectIndex  (non-estimated)
Min glance duration: 50 ms  (consecutive runs < 50 ms reclassified as No AoI)
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"   # non-estimated
MIN_GAZE_MS = 50

MIRROR_VALS = {"Left (class 2)", "Right (class 2)", "Left (class 4)", "Right (class 4)"}
NO_AOI_VAL  = "No AoI"
CATEGORIES  = ["Mirror AOI", "Other AOI", "No AoI", "NaN"]

# Colours: (cond, drive) -> mirror-AOI colour  (D1 light, D2 dark)
AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",   # light pink
    ("CMS",    "2"): "#E91E63",   # deep pink
    ("Mirror", "1"): "#FFAB40",   # light orange
    ("Mirror", "2"): "#E65100",   # deep orange
}
COLOR_OTHER  = "#757575"   # darker grey
COLOR_NO_AOI = "#CFD8DC"   # light blue-grey

DRIVES     = ["1", "2"]
CONDITIONS = ["CMS", "Mirror"]
# All 4 bar types in left-to-right order within each TP group
BAR_KEYS = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]


# ── Helpers ───────────────────────────────────────────────────────────────

def classify(val):
    if pd.isna(val):
        return "NaN"
    s = str(val).strip()
    if s in MIRROR_VALS:
        return "Mirror AOI"
    if s == NO_AOI_VAL:
        return "No AoI"
    return "Other AOI"


def apply_min_duration(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    """Reclassify AOI runs shorter than min_ms to No AoI."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return vals

    changes    = np.empty(n, dtype=bool)
    changes[0] = True
    for k in range(1, n):
        changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)

    unique_runs, first_idx = np.unique(run_id, return_index=True)
    last_idx = np.concatenate([first_idx[1:] - 1, [n - 1]])

    out = vals.copy()
    for uid, fi, li in zip(unique_runs, first_idx, last_idx):
        v = vals[fi]
        if pd.isna(v) or str(v).strip() in ("No AoI", "NaN"):
            continue
        if ts[li] - ts[fi] < min_ms:
            out[fi:li + 1] = NO_AOI_VAL
    return out


def drive_section_mask(df):
    em         = df["EventMarker"].astype(str)
    start_rows = df[em.str.contains("START_DRIVE", na=False)]
    end_rows   = df[em.str.contains("END_DRIVE",   na=False)]
    if len(start_rows) == 0 or len(end_rows) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= start_rows["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= end_rows["Timestamp"].iloc[0])


# ── Accumulate counts per TP x condition x drive ──────────────────────────

TP_LABELS = [f"TP{i}" for i in range(1, 11)]

counts = {(tp, cond, drv): {cat: 0 for cat in CATEGORIES}
          for tp in TP_LABELS for cond in CONDITIONS for drv in DRIVES}
totals = {(tp, cond, drv): 0
          for tp in TP_LABELS for cond in CONDITIONS for drv in DRIVES}

for tp in TP_LABELS:
    for cond in CONDITIONS:
        for drv in DRIVES:
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                print(f"  WARNING: missing {os.path.basename(fpath)}")
                continue
            df       = pd.read_csv(fpath, low_memory=False)
            mask     = drive_section_mask(df)
            df_drive = df.loc[mask].reset_index(drop=True)

            aoi_filtered = apply_min_duration(
                df_drive[AOI_COL].values,
                df_drive["Timestamp"].values,
            )
            for val in aoi_filtered:
                counts[(tp, cond, drv)][classify(val)] += 1
            totals[(tp, cond, drv)] += len(df_drive)

    row_str = "  ".join(
        f"{cond} D{drv}: {totals[(tp,cond,drv)]:,}"
        for cond in CONDITIONS for drv in DRIVES
    )
    print(f"{tp}  {row_str}")

# ── Percentages (fold NaN into No AoI) ────────────────────────────────────

pct = {}
for key in counts:
    tot = totals[key]
    p = {cat: (counts[key][cat] / tot * 100 if tot > 0 else 0.0)
         for cat in CATEGORIES}
    p["No AoI"] += p.pop("NaN")
    pct[key] = p

PLOT_CATS = ["Mirror AOI", "Other AOI"]   # No AoI omitted for visibility


# ── Bar positions ──────────────────────────────────────────────────────────

n_tp       = len(TP_LABELS)
bar_w      = 0.20
inner_gap  = 0.03    # D1 <-> D2 within same condition
outer_gap  = 0.12    # CMS pair <-> Mirror pair
inter_grp  = 0.28    # between TP groups
group_w    = 4 * bar_w + 2 * inner_gap + outer_gap

x_positions = {}   # (tp_idx, cond, drv) -> x centre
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

# One bottom-tracker per (xi, cond, drv)
bottoms = {(xi, cond, drv): 0.0
           for xi in range(n_tp) for cond in CONDITIONS for drv in DRIVES}

for cat in PLOT_CATS:
    for xi, tp in enumerate(TP_LABELS):
        for cond, drv in BAR_KEYS:
            h   = pct[(tp, cond, drv)][cat]
            b   = bottoms[(xi, cond, drv)]
            xp  = x_positions[(xi, cond, drv)]

            if cat == "Mirror AOI":
                color = AOI_COLORS[(cond, drv)]
            elif cat == "Other AOI":
                color = COLOR_OTHER
            else:
                color = COLOR_NO_AOI

            ax.bar(xp, h, bottom=b, color=color, width=bar_w,
                   edgecolor="white", linewidth=0.4)

            # Label if segment >= 3 %
            if h >= 3.0:
                txt_col = "#333333" if color == COLOR_NO_AOI else "white"
                ax.text(xp, b + h / 2, f"{h:.1f}%",
                        ha="center", va="center",
                        fontsize=5.5, color=txt_col, fontweight="bold")

            bottoms[(xi, cond, drv)] += h

# ── Decoration ────────────────────────────────────────────────────────────

# TP group tick labels
ax.set_xticks(x_tick)
ax.set_xticklabels(TP_LABELS, fontsize=9)

# Sub-labels: D1/D2 directly under each bar, CMS/Mirror spanning the pair
for xi in range(n_tp):
    for cond, drv in BAR_KEYS:
        xp = x_positions[(xi, cond, drv)]
        ax.text(xp, -2.2, f"D{drv}", ha="center", va="top",
                fontsize=5.5, color="#444444")

    # CMS label centred between D1 and D2
    x_cms_centre = (x_positions[(xi, "CMS", "1")] + x_positions[(xi, "CMS", "2")]) / 2
    x_mir_centre = (x_positions[(xi, "Mirror", "1")] + x_positions[(xi, "Mirror", "2")]) / 2
    ax.text(x_cms_centre, -4.8, "CMS",    ha="center", va="top", fontsize=6,   color="#222222")
    ax.text(x_mir_centre, -4.8, "Mirror", ha="center", va="top", fontsize=6,   color="#222222")

ax.set_ylabel("% of AoI hits", fontsize=11)
ax.set_title(
    "Gaze distribution per participant — Drive section (TP1-10)\n"
    "ET_IntersectionObjectIndex  |  min glance 50 ms",
    fontsize=12, pad=10
)
ax.set_ylim(0, 20)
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
    mpatches.Patch(color=COLOR_OTHER,                  label="Other AoI:s"),
]
ax.legend(handles=legend_handles[::-1],
          loc="upper right", framealpha=0.9, fontsize=8,
          title="Gaze category", title_fontsize=8)

# n= row counts below CMS/Mirror labels
for xi, tp in enumerate(TP_LABELS):
    for cond, drv in BAR_KEYS:
        xp = x_positions[(xi, cond, drv)]
        n  = totals[(tp, cond, drv)]
        ax.text(xp, -7.5, f"{n//1000:.0f}k",
                ha="center", va="top", fontsize=4.5, color="#888888")

plt.tight_layout()
out_path = os.path.join(out_dir, "gaze_distribution_stacked_CMS_vs_Mirror.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
