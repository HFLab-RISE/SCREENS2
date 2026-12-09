"""
Glance duration raster — REVERSING section (TP1-10).

Each glance is drawn as a horizontal bar:
  left edge  = glance onset (elapsed s from START_REVERSE)
  bar width  = glance duration (s)
  row        = condition (CMS D1 / CMS D2 / Mirror D1 / Mirror D2)

Section : START_REVERSE -> END_REVERSE
AOI     : Left/Right class 2 & class 4
Filters : gap-fill <= 75 ms | glance threshold >= 100 ms

Output  : All TPs (100ms)/Reversing/glance_duration_raster_rev.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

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
Y_POS     = {k: i for i, k in enumerate(BAR_KEYS)}   # row index per condition
TP_LABELS = [f"TP{i}" for i in range(1, 11)]

BAR_HEIGHT = 0.275  # height of each glance rectangle (out of 1.0 row)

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
    """Return list of (onset_s, duration_s) for each mirror glance >= MIN_GAZE_MS."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    chg    = np.empty(n, bool); chg[0] = True
    for k in range(1, n):
        chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    result = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        dur_ms = ts[l] - ts[f]
        if dur_ms >= MIN_GAZE_MS:
            result.append((t_elapsed[f], dur_ms / 1000.0))   # onset_s, dur_s
    return result


# ── Load data ─────────────────────────────────────────────────────────────────
# glances[(tp, cond, drv)] = [(onset_s, dur_s), ...]
glances = {}
max_elapsed = {}   # total reverse duration per file (for x-axis limit)

for tp in TP_LABELS:
    for key in BAR_KEYS:
        cond, drv = key
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            glances[(tp, key)] = []
            max_elapsed[(tp, key)] = 0
            continue
        df   = pd.read_csv(fpath, low_memory=False)
        mask = reverse_section_mask(df)
        if not mask.any():
            glances[(tp, key)] = []
            max_elapsed[(tp, key)] = 0
            continue
        df_r    = df.loc[mask].reset_index(drop=True)
        t_el    = elapsed_seconds(df_r)
        filled  = fill_short_gaps(df_r[AOI_COL].values, df_r["Timestamp"].values)
        gl      = get_glances(filled, df_r["Timestamp"].values, t_el)
        glances[(tp, key)]     = gl
        max_elapsed[(tp, key)] = t_el[-1] if len(t_el) else 0


# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(28, 8), sharey=True)
fig.suptitle(
    "Mirror glance durations — REVERSING section (TP1-10)\n"
    f"ET_IntersectionObjectIndex  |  min {MIN_GAZE_MS} ms  |  "
    f"{GAP_FILL_MS} ms gap-fill  |  bar width = glance duration",
    fontsize=13, y=1.02
)

n_conds = len(BAR_KEYS)

for idx, tp in enumerate(TP_LABELS):
    ax = axes[idx // 5][idx % 5]

    # x limit = longest reverse section among all conditions for this TP
    x_max = max((max_elapsed[(tp, k)] for k in BAR_KEYS), default=0)
    if x_max == 0:
        x_max = 80

    for key in BAR_KEYS:
        yi  = Y_POS[key]
        col = AOI_COLORS[key]
        gl  = glances[(tp, key)]
        n   = len(gl)

        # draw one horizontal rectangle per glance
        for onset_s, dur_s in gl:
            ax.barh(
                yi, dur_s, left=onset_s,
                height=BAR_HEIGHT,
                color=col, alpha=0.75,
                edgecolor="none",
                zorder=3,
            )

        # glance count label on the right
        ax.text(x_max * 1.01, yi, f"n={n}",
                va="center", ha="left", fontsize=7,
                color=col, clip_on=False)

    ax.set_title(tp, fontsize=10, fontweight="bold")
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.6, n_conds - 0.4)
    ax.set_yticks(range(n_conds))
    ax.set_yticklabels([LABELS[k] for k in BAR_KEYS], fontsize=8)
    ax.set_xlabel("Elapsed time (s)", fontsize=8)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # only show y-tick labels on leftmost column
    if idx % 5 != 0:
        ax.tick_params(labelleft=False)

# legend
legend_handles = [
    mpatches.Patch(facecolor=AOI_COLORS[k], label=LABELS[k], alpha=0.75)
    for k in BAR_KEYS
]
mean_handle = plt.Line2D([0], [0], color="grey", lw=1.2, linestyle="--",
                         label="Mean duration (per condition)")
fig.legend(handles=legend_handles + [mean_handle],
           loc="lower center", ncol=5, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
out = os.path.join(out_dir, "glance_duration_raster_rev.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
