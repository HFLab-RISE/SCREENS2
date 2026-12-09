"""
linegraph_subjective.py

Line graphs of subjective ratings (KSS, VFS, NASA-TLX mental demand)
across Pre-drive, Post-Drive-1, and Post-Drive-2, split by condition
(CMS vs Mirror). Individual TP lines shown faintly in background.

Data source: merged/TP_order_conditions_Comments_Subjective_results_FINAL.xlsx

Output: All TPs (100ms)/Reversing/linegraph_subjective.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", category=RuntimeWarning)

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())
xlsx     = os.path.join(base_dir, "merged",
                        "TP_order_conditions_Comments_Subjective_results_FINAL.xlsx")
out_dir  = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
os.makedirs(out_dir, exist_ok=True)

SHEETS    = ["Lastbil 1 Subjective results", "Lastbil 2 Subjective results"]
DATA_ROWS = range(7, 17)

COL_COND    = 1
COL_KSS_PRE = 3
COL_VFS_PRE = [4, 5, 6, 7, 8, 9]
COL_KSS_D1  = 11
COL_VFS_D1  = 14
COL_NASA_D1 = 18
COL_KSS_D2  = 28
COL_VFS_D2  = 31
COL_NASA_D2 = 35

COND_COLOR  = {"CMS": "#E91E63", "Mirror": "#E65100"}
COND_MARKER = {"CMS": "o",       "Mirror": "s"}


# ── Data collection ───────────────────────────────────────────────────────────

records = []
for sheet in SHEETS:
    raw = pd.read_excel(xlsx, sheet_name=sheet, header=None)
    for r in DATA_ROWS:
        row  = raw.iloc[r]
        cond = "CMS" if "CMS" in str(row[COL_COND]) else "Mirror"
        tp   = f"TP{int(row[0])}"
        vfs_pre = float(np.nanmean(
            [pd.to_numeric(row[c], errors="coerce") for c in COL_VFS_PRE]))
        records.append({
            "tp": tp, "cond": cond,
            "KSS_Pre":  pd.to_numeric(row[COL_KSS_PRE],  errors="coerce"),
            "VFS_Pre":  vfs_pre,
            "KSS_D1":   pd.to_numeric(row[COL_KSS_D1],   errors="coerce"),
            "VFS_D1":   pd.to_numeric(row[COL_VFS_D1],   errors="coerce"),
            "NASA_D1":  pd.to_numeric(row[COL_NASA_D1],  errors="coerce"),
            "KSS_D2":   pd.to_numeric(row[COL_KSS_D2],   errors="coerce"),
            "VFS_D2":   pd.to_numeric(row[COL_VFS_D2],   errors="coerce"),
            "NASA_D2":  pd.to_numeric(row[COL_NASA_D2],  errors="coerce"),
        })

df = pd.DataFrame(records)


# ── Plot ──────────────────────────────────────────────────────────────────────

PANELS = [
    {
        "title":   "Mental Demand (NASA-TLX)",
        "cols":    {"D1": "NASA_D1", "D2": "NASA_D2"},
        "xticks":  ["D1", "D2"],
        "ylim":    (1, 5),
    },
    {
        "title":   "Visual Fatigue (VFS)",
        "cols":    {"Pre": "VFS_Pre", "D1": "VFS_D1", "D2": "VFS_D2"},
        "xticks":  ["Pre", "D1", "D2"],
        "ylim":    (1, 5),
    },
    {
        "title":   "Sleepiness (KSS)",
        "cols":    {"Pre": "KSS_Pre", "D1": "KSS_D1", "D2": "KSS_D2"},
        "xticks":  ["Pre", "D1", "D2"],
        "ylim":    (1, 9),
    },
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4),
                          gridspec_kw={"wspace": 0.12})
fig.suptitle(
    "Subjective ratings — CMS vs Mirror  (N=10, mean ± 95% CI)",
    fontsize=12, fontweight="bold", y=1.02,
)

for ax, panel in zip(axes, PANELS):
    xticks = panel["xticks"]
    x      = np.arange(len(xticks))
    cols   = panel["cols"]

    for cond in ["CMS", "Mirror"]:
        sub = df[df["cond"] == cond]
        color  = COND_COLOR[cond]
        marker = COND_MARKER[cond]

        # Individual TP dots (no connecting lines)
        tp_marker = "o" if cond == "CMS" else "s"
        for _, tp_row in sub.iterrows():
            for xi, t in enumerate(xticks):
                if t not in cols:
                    continue
                v = pd.to_numeric(tp_row[cols[t]], errors="coerce")
                if pd.isna(v):
                    continue
                ax.plot(xi, v, tp_marker, color=color,
                        alpha=0.25, markersize=4, zorder=1)

        # Group mean ± 95% CI — only at time points that have data
        means = []; cis = []; x_data = []
        for xi, t in enumerate(xticks):
            if t not in cols:
                continue
            col  = cols[t]
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().values
            m    = vals.mean()
            ci   = 1.96 * vals.std() / np.sqrt(len(vals))
            means.append(m); cis.append(ci); x_data.append(xi)

        ax.plot(x_data, means, color=color, marker=marker,
                linewidth=0.9, markersize=7,
                markeredgecolor="white", markeredgewidth=0.8,
                zorder=4, label=cond)
        ax.errorbar(x_data, means, yerr=cis,
                    fmt="none", color=color,
                    capsize=3, linewidth=0.7, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(xticks, fontsize=10)
    ax.set_ylim(panel["ylim"])
    ax.set_ylabel("")
    ax.set_title(panel["title"], fontsize=11, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.5)
    ax.tick_params(labelsize=9)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)

# Legend
handles = [
    Line2D([0], [0], color=COND_COLOR["CMS"],    marker="o",
           linewidth=2, markersize=7,
           markeredgecolor="white", markeredgewidth=0.8, label="CMS"),
    Line2D([0], [0], color=COND_COLOR["Mirror"], marker="s",
           linewidth=2, markersize=7,
           markeredgecolor="white", markeredgewidth=0.8, label="Mirror"),
]
fig.legend(handles=handles, loc="lower center", ncol=2,
           fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.06))

out_path = os.path.join(out_dir, "linegraph_subjective.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved: {out_path}")
