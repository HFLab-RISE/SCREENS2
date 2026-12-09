"""
Glance duration vs elapsed time — REVERSING section (TP1-10).
Variant of time_scatter_grid_rev.png using vertical bars instead of dots.

Each glance is drawn as a vertical bar from y=0 up to its duration (ms),
positioned at its onset time (elapsed seconds from START_REVERSE).

Output: All TPs (100ms)/Reversing/time_scatter_bars_rev.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 100
GAP_FILL_MS = 75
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
BAR_KEYS  = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
TP_LABELS = [f"TP{i}" for i in range(1, 11)]


# ── Helpers ───────────────────────────────────────────────────────────────────
def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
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


def reverse_section_mask(df):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains("START_REVERSE", na=False)]
    e  = df[em.str.contains("END_REVERSE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(False, index=df.index)
    return ((df["Timestamp"] >= s["Timestamp"].iloc[0]) &
            (df["Timestamp"] <= e["Timestamp"].iloc[0]))


def elapsed_seconds(df_rev):
    ts = df_rev["Timestamp"].values.astype(float)
    return (ts - ts[0]) / 1000.0


def get_glances(aoi_vals, timestamps, t_elapsed):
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
            result.append((t_elapsed[f], dur))
    return result


# ── Load data ─────────────────────────────────────────────────────────────────
glance_data = {}

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            glance_data[(tp, key)] = []
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = reverse_section_mask(df)
        if not mask.any():
            glance_data[(tp, key)] = []
            continue
        df_r = df.loc[mask].reset_index(drop=True)
        t_el = elapsed_seconds(df_r)
        filled = fill_short_gaps(df_r[AOI_COL].values, df_r["Timestamp"].values)
        glance_data[(tp, key)] = get_glances(filled, df_r["Timestamp"].values, t_el)


# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(28, 10), sharey=False)
fig.suptitle(
    "Mirror glance duration vs. elapsed reverse time — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  {GAP_FILL_MS} ms gap-fill"
    f"  |  bar height = glance duration  |  line = condition mean",
    fontsize=13, y=1.02
)

for idx, tp in enumerate(TP_LABELS):
    ax      = axes[idx // 5][idx % 5]
    present = [k for k in BAR_KEYS if glance_data[(tp, k)]]

    if not present:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa", fontsize=9)
        ax.set_title(tp, fontsize=10, fontweight="bold")
        continue

    for key in present:
        col  = AOI_COLORS[key]
        data = glance_data[(tp, key)]
        t_s  = np.array([t for t, _ in data])
        durs = np.array([d for _, d in data])

        # Vertical bars from 0 up to duration
        ax.vlines(t_s, 0, durs,
                  colors=col, lw=1.2, alpha=0.55,
                  zorder=2, label=LABELS[key])

        # Horizontal mean line
        if len(durs) >= 1:
            mn = np.mean(durs)
            ax.axhline(mn, color=col, lw=1.8, alpha=0.9, zorder=3)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if idx % 5 == 0:
        ax.set_ylabel("Glance duration (ms)", fontsize=9)
    if idx // 5 == 1:
        ax.set_xlabel("Elapsed time (s)", fontsize=8)

# Legend
legend_handles = [
    mpatches.Patch(facecolor=AOI_COLORS[k], label=LABELS[k], alpha=0.75)
    for k in BAR_KEYS
]
mean_handle = mlines.Line2D([0], [0], color="grey", lw=1.8,
                             label="Mean duration (per condition)")
fig.legend(handles=legend_handles + [mean_handle],
           loc="lower center", ncol=5, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
out = os.path.join(out_dir, "time_scatter_bars_rev.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
