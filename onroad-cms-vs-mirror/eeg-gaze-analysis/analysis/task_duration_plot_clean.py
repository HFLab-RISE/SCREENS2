"""
task_duration_plot_clean.py

Same as task_duration_plot.py but without individual TP dots
and without the divider line between CMS and Mirror.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
OUT_DIR    = os.path.join(BASE_DIR, "All TPs (100ms)", "Reversing")
os.makedirs(OUT_DIR, exist_ok=True)

TP_LABELS = [f"TP{i}" for i in range(1, 11)]

SECTION_MARKERS = {
    "reversing": ("START_REVERSE", "END_REVERSE"),
    "driving":   ("START_DRIVE",   "END_DRIVE"),
}

COND_COLOR = {"CMS": "#E91E63", "Mirror": "#E65100"}
DRIVE_ALPHA = {1: 0.38, 2: 0.22}


def get_duration_ms(fpath, section):
    sm, em_str = SECTION_MARKERS[section]
    try:
        df = pd.read_csv(fpath, low_memory=False, usecols=["Timestamp", "EventMarker"])
    except Exception:
        return None
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    em = df["EventMarker"].astype(str)
    s_rows = df[em.str.contains(sm,     na=False)]
    e_rows = df[em.str.contains(em_str, na=False)]
    if len(s_rows) == 0 or len(e_rows) == 0:
        return None
    return float(e_rows["Timestamp"].iloc[0] - s_rows["Timestamp"].iloc[0])


def collect_durations():
    rows = []
    for tp in TP_LABELS:
        for cond in ["CMS", "Mirror"]:
            for drv in [1, 2]:
                fname = f"{tp}_{cond}_drive{drv}.csv"
                fpath = os.path.join(MERGED_DIR, fname)
                if not os.path.exists(fpath):
                    continue
                for sec in ["reversing", "driving"]:
                    dur = get_duration_ms(fpath, sec)
                    if dur is not None:
                        rows.append({"tp": tp, "cond": cond, "drive": drv,
                                     "section": sec, "duration_ms": dur})
    return pd.DataFrame(rows)


def plot_durations(df):
    sections = ["driving", "reversing"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4),
                             gridspec_kw={"wspace": 0.32})

    for ax, section in zip(axes, sections):
        sub = df[df["section"] == section].copy()

        if section == "reversing":
            sub["dur"] = sub["duration_ms"] / 1000
            unit = "s"
        else:
            sub["dur"] = sub["duration_ms"] / 60000
            unit = "min"

        x_map    = {("CMS", 1): 0, ("CMS", 2): 1,
                    ("Mirror", 1): 3, ("Mirror", 2): 4}
        x_labels = ["CMS\nD1", "CMS\nD2", "", "Mirror\nD1", "Mirror\nD2"]
        xticks   = [0, 1, 3, 4]

        # Mean ± 95% CI bars only (no individual dots)
        for (cond, drv), grp in sub.groupby(["cond", "drive"]):
            xpos = x_map[(cond, drv)]
            m    = grp["dur"].mean()
            ci   = 1.96 * grp["dur"].std() / np.sqrt(len(grp))
            ax.bar(xpos, m, width=0.55,
                   color=COND_COLOR[cond],
                   alpha=DRIVE_ALPHA[drv],
                   zorder=1, edgecolor="none")
            ax.errorbar(xpos, m, yerr=ci,
                        fmt="none", color="black",
                        capsize=3, linewidth=0.6, zorder=5)
            ax.plot(xpos, m, "D",
                    color=COND_COLOR[cond], markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8,
                    zorder=6)

        ax.set_xticks(xticks)
        ax.set_xticklabels([x_labels[i] for i in xticks], fontsize=9)
        ax.set_xlim(-0.7, 4.7)
        ylabel = "Mean Task Duration (s)" if section == "reversing" else "Mean Task Duration (min)"
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(section.capitalize(), fontsize=12, fontweight="bold")
        ax.set_facecolor("white")
        ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.8)
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)

    handles = [
        Line2D([0], [0], color=COND_COLOR["CMS"],    label="CMS",    linewidth=3),
        Line2D([0], [0], color=COND_COLOR["Mirror"], label="Mirror", linewidth=3),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=8.5, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Task duration — CMS vs Mirror  (N=10, mean ± 95% CI)",
                 fontsize=13, fontweight="bold", y=1.02)

    out_path = os.path.join(OUT_DIR, "GROUP_task_duration_CMS_vs_Mirror_clean.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    print("Collecting durations...")
    df = collect_durations()
    print(f"  {len(df)} records collected")
    plot_durations(df)
    print("\nDone.")
