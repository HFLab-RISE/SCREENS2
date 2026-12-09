"""
Bar chart — mean mirror glance duration (ms) per participant (TP1-10).
Drive section only (START_DRIVE -> END_DRIVE).
Four bars per TP: CMS D1, CMS D2, Mirror D1, Mirror D2.
Error bars = ±1 SE across individual glances within that drive.
n = number of mirror glances shown below each bar.

A glance = consecutive run on ET_IntersectionObjectIndex >= 50 ms, mirror AOI only.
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

CONDITIONS = ["CMS", "Mirror"]
DRIVES     = ["1", "2"]
BAR_KEYS   = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS  = [f"TP{i}" for i in range(1, 11)]


# ── Helpers ───────────────────────────────────────────────────────────────

def drive_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_DRIVE", na=False)]
    e  = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def get_mirror_durations(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    """Return list of mirror glance durations (ms) for runs >= min_ms."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    changes    = np.empty(n, dtype=bool)
    changes[0] = True
    for k in range(1, n):
        changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    durs   = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= min_ms:
            durs.append(dur)
    return durs


# ── Accumulate durations per TP × condition × drive ───────────────────────

mean_dur = {}
se_dur   = {}
n_gl     = {}

for tp in TP_LABELS:
    for cond in CONDITIONS:
        for drv in DRIVES:
            key   = (tp, cond, drv)
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                print(f"  WARNING: missing {os.path.basename(fpath)}")
                mean_dur[key] = 0.0
                se_dur[key]   = 0.0
                n_gl[key]     = 0
                continue
            df       = pd.read_csv(fpath, low_memory=False)
            mask     = drive_section_mask(df)
            df_drive = df.loc[mask].reset_index(drop=True)
            durs     = get_mirror_durations(df_drive[AOI_COL].values,
                                            df_drive["Timestamp"].values)
            if len(durs) > 1:
                mean_dur[key] = np.mean(durs)
                se_dur[key]   = np.std(durs, ddof=1) / np.sqrt(len(durs))
            elif len(durs) == 1:
                mean_dur[key] = durs[0]
                se_dur[key]   = 0.0
            else:
                mean_dur[key] = 0.0
                se_dur[key]   = 0.0
            n_gl[key] = len(durs)

    row = "  ".join(
        f"{cond} D{drv}: {mean_dur[(tp,cond,drv)]:.0f}ms "
        f"(n={n_gl[(tp,cond,drv)]})"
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
        h     = mean_dur[key]
        se    = se_dur[key]
        color = AOI_COLORS[(cond, drv)]

        ax.bar(xp, h, color=color, width=bar_w,
               edgecolor="white", linewidth=0.4)

        # Error bar (±1 SE)
        if se > 0:
            ax.errorbar(xp, h, yerr=se, fmt="none",
                        color="#333333", capsize=2.5, capthick=0.8,
                        elinewidth=0.8, zorder=5)

        # Value label inside bar if tall enough
        if h >= 30:
            ax.text(xp, h / 2, f"{h:.0f}",
                    ha="center", va="center",
                    fontsize=5.5, color="white", fontweight="bold")

        # n= below bar
        ax.text(xp, -12, f"n={n_gl[key]}",
                ha="center", va="top", fontsize=4.5, color="#888888")


# ── Decoration ────────────────────────────────────────────────────────────

ax.set_xticks(x_tick)
ax.set_xticklabels(TP_LABELS, fontsize=9)

for xi in range(n_tp):
    for cond, drv in BAR_KEYS:
        ax.text(x_positions[(xi, cond, drv)], -22,
                f"D{drv}", ha="center", va="top", fontsize=5.5, color="#444444")
    ax.text((x_positions[(xi, "CMS",    "1")] + x_positions[(xi, "CMS",    "2")]) / 2,
            -32, "CMS",    ha="center", va="top", fontsize=6, color="#222222")
    ax.text((x_positions[(xi, "Mirror", "1")] + x_positions[(xi, "Mirror", "2")]) / 2,
            -32, "Mirror", ha="center", va="top", fontsize=6, color="#222222")

ax.set_ylabel("Mean mirror glance duration (ms)", fontsize=11)
ax.set_title(
    "Mean mirror glance duration per participant — Drive section (TP1-10)\n"
    "ET_IntersectionObjectIndex  |  min glance 50 ms  |  error bars = ±1 SE",
    fontsize=12, pad=10
)
ax.yaxis.grid(True, alpha=0.25, linestyle="--")
ax.set_axisbelow(True)
ax.set_ylim(bottom=0)

for xi in range(n_tp - 1):
    mid = (x_positions[(xi, "Mirror", "2")] + x_positions[(xi + 1, "CMS", "1")]) / 2
    ax.axvline(x=mid, color="#cccccc", linewidth=0.8, linestyle="--", zorder=0)

legend_handles = [
    mpatches.Patch(color=AOI_COLORS[("CMS",    "1")], label="CMS AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("CMS",    "2")], label="CMS AoI (D2)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "1")], label="Mirror AoI (D1)"),
    mpatches.Patch(color=AOI_COLORS[("Mirror", "2")], label="Mirror AoI (D2)"),
]
ax.legend(handles=legend_handles[::-1], loc="upper right",
          framealpha=0.9, fontsize=8, title="Gaze category", title_fontsize=8)

plt.tight_layout()
out_path = os.path.join(out_dir, "gaze_glance_duration_bars.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
