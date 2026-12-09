"""
Stacked bar chart — mirror glance rate (glances / min) per participant (TP1-10).
Drive section only (START_DRIVE -> END_DRIVE).
Four bars per TP: CMS D1, CMS D2, Mirror D1, Mirror D2.
A glance = consecutive run on same AOI >= 50 ms.
2 stacked categories (rate per minute):
  1. Mirror AOI  -- Left/Right (class 2) + Left/Right (class 4)
                    CMS = pink family, Mirror = orange family; D1 light, D2 dark
  2. Other AoI:s -- Instrument cluster, SID, Buttons, Class 5, Class 6, ...

Source column: ET_IntersectionObjectIndex  (non-estimated)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 50

MIRROR_VALS = {"Left (class 2)", "Right (class 2)", "Left (class 4)", "Right (class 4)"}
NO_AOI_VALS = {"No AoI", "NaN"}

AOI_COLORS = {
    ("CMS",    "1"): "#F48FB1",   # light pink   (D1)
    ("CMS",    "2"): "#E91E63",   # deep pink    (D2)
    ("Mirror", "1"): "#FFAB40",   # light orange (D1)
    ("Mirror", "2"): "#E65100",   # deep orange  (D2)
}
COLOR_OTHER       = "#757575"
COLOR_OTHER_LIGHT = "#BDBDBD"

CONDITIONS = ["CMS", "Mirror"]
DRIVES     = ["1", "2"]
BAR_KEYS   = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]


# ── Helpers ───────────────────────────────────────────────────────────────

def drive_section_mask(df):
    em   = df["EventMarker"].astype(str)
    s    = df[em.str.contains("START_DRIVE", na=False)]
    e    = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def drive_duration_min(df):
    em   = df["EventMarker"].astype(str)
    s    = df[em.str.contains("START_DRIVE", na=False)]
    e    = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 1000.0 / 60.0


def count_glances(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    """Count discrete glances >= min_ms. Returns (n_mirror, n_other)."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0, 0
    changes    = np.empty(n, dtype=bool)
    changes[0] = True
    for k in range(1, n):
        changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    n_mirror = 0
    n_other  = 0
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() in NO_AOI_VALS:
            continue
        if ts[l] - ts[f] < min_ms:
            continue
        if str(v).strip() in MIRROR_VALS:
            n_mirror += 1
        else:
            n_other += 1
    return n_mirror, n_other


# ── Accumulate rates per TP × condition × drive ───────────────────────────

TP_LABELS = [f"TP{i}" for i in range(1, 11)]

mirror_rate = {}
other_rate  = {}

for tp in TP_LABELS:
    for cond in CONDITIONS:
        for drv in DRIVES:
            key   = (tp, cond, drv)
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                print(f"  WARNING: missing {os.path.basename(fpath)}")
                mirror_rate[key] = 0.0
                other_rate[key]  = 0.0
                continue
            df       = pd.read_csv(fpath, low_memory=False)
            dur      = drive_duration_min(df)
            mask     = drive_section_mask(df)
            df_drive = df.loc[mask].reset_index(drop=True)
            nm, no   = count_glances(df_drive[AOI_COL].values,
                                     df_drive["Timestamp"].values)
            mirror_rate[key] = nm / dur if dur > 0 else 0.0
            other_rate[key]  = no / dur if dur > 0 else 0.0

    row = "  ".join(
        f"{cond} D{drv}: {mirror_rate[(tp,cond,drv)]:.1f}m + {other_rate[(tp,cond,drv)]:.1f}o gl/min"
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
        key   = (tp, cond, drv)
        xp    = x_positions[(xi, cond, drv)]
        rm    = mirror_rate[key]
        ro    = other_rate[key]
        mc    = AOI_COLORS[(cond, drv)]
        oc    = COLOR_OTHER if drv == "2" else COLOR_OTHER_LIGHT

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


# ── Decoration ────────────────────────────────────────────────────────────

ax.set_xticks(x_tick)
ax.set_xticklabels(TP_LABELS, fontsize=9)

for xi in range(n_tp):
    for cond, drv in BAR_KEYS:
        xp = x_positions[(xi, cond, drv)]
        ax.text(xp, -0.45, f"D{drv}", ha="center", va="top",
                fontsize=5.5, color="#444444")
    x_cms_c = (x_positions[(xi, "CMS",    "1")] + x_positions[(xi, "CMS",    "2")]) / 2
    x_mir_c = (x_positions[(xi, "Mirror", "1")] + x_positions[(xi, "Mirror", "2")]) / 2
    ax.text(x_cms_c, -0.9, "CMS",    ha="center", va="top", fontsize=6, color="#222222")
    ax.text(x_mir_c, -0.9, "Mirror", ha="center", va="top", fontsize=6, color="#222222")

ax.set_ylabel("Glances / min", fontsize=11)
ax.set_title(
    "Glance rate per participant — Drive section (TP1-10)\n"
    "ET_IntersectionObjectIndex  |  min glance 50 ms",
    fontsize=12, pad=10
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
ax.legend(handles=legend_handles[::-1],
          loc="upper right", framealpha=0.9, fontsize=8,
          title="Gaze category", title_fontsize=8)

plt.tight_layout()
out_path = os.path.join(out_dir, "gaze_glance_rate_stacked.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
