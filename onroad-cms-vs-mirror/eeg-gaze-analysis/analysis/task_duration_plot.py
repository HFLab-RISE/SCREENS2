"""
task_duration_plot.py

Mean task duration (reversing / driving section) per condition,
comparing CMS vs Mirror across Drive 1 and Drive 2.

One dot per TP, connected across drives per condition.
Mean ± SD shown as bar + whiskers.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
DRIVE_ALPHA = {1: 1.0, 2: 0.55}
DRIVE_MARKER = {1: "o", 2: "s"}


def get_duration_ms(fpath, section):
    sm, em_str = SECTION_MARKERS[section]
    needed = ["Timestamp", "EventMarker"]
    try:
        df = pd.read_csv(fpath, low_memory=False, usecols=needed)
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 6),
                             gridspec_kw={"wspace": 0.32})

    for ax, section in zip(axes, sections):
        sub = df[df["section"] == section].copy()

        # Convert units
        if section == "reversing":
            sub["dur"] = sub["duration_ms"] / 1000        # → seconds
            unit = "s"
        else:
            sub["dur"] = sub["duration_ms"] / 60000       # → minutes
            unit = "min"

        # x positions: CMS=0,1  Mirror=2,3  (drives 1,2)
        x_map = {("CMS", 1): 0, ("CMS", 2): 1,
                 ("Mirror", 1): 3, ("Mirror", 2): 4}
        x_labels = ["CMS\nD1", "CMS\nD2", "", "Mirror\nD1", "Mirror\nD2"]
        xticks   = [0, 1, 3, 4]

        # Individual dots
        for (cond, drv), grp in sub.groupby(["cond", "drive"]):
            xpos = x_map[(cond, drv)]
            jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(grp))
            ax.scatter(
                xpos + jitter, grp["dur"],
                color=COND_COLOR[cond],
                alpha=DRIVE_ALPHA[drv],
                marker="o",
                s=40, zorder=4, edgecolors="white", linewidths=0.5,
            )

        # Mean ± 95% CI bars
        for (cond, drv), grp in sub.groupby(["cond", "drive"]):
            xpos = x_map[(cond, drv)]
            m    = grp["dur"].mean()
            ci   = 1.96 * grp["dur"].std() / np.sqrt(len(grp))
            ax.bar(xpos, m, width=0.55,
                   color=COND_COLOR[cond],
                   alpha=0.22 if drv == 2 else 0.38,
                   zorder=1, edgecolor="none")
            ax.errorbar(xpos, m, yerr=ci,
                        fmt="none", color="black",
                        capsize=4, linewidth=1.0, zorder=5)
            ax.plot(xpos, m, "D",
                    color=COND_COLOR[cond], markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8,
                    zorder=6)

        # Divider between CMS and Mirror groups
        ax.axvline(2, color="#cccccc", linewidth=1, linestyle="--", zorder=0)

        ax.set_xticks(xticks)
        ax.set_xticklabels([x_labels[i] for i in xticks], fontsize=9)
        ax.set_xlim(-0.7, 4.7)
        ylabel = "Mean Task Duration (s)" if section == "reversing" else "Mean Task Duration (min)"
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(section.capitalize(), fontsize=12, fontweight="bold")
        ax.set_facecolor("white")
        ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.8)
        ax.tick_params(labelsize=8)


    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="grey", label="D1",
               markersize=7, linewidth=0),
        Line2D([0], [0], marker="o", color="grey", label="D2",
               markersize=7, linewidth=0, alpha=0.55),
        Line2D([0], [0], color=COND_COLOR["CMS"],    label="CMS",    linewidth=3),
        Line2D([0], [0], color=COND_COLOR["Mirror"], label="Mirror", linewidth=3),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               fontsize=8.5, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Task duration — CMS vs Mirror  (N=10, mean ± 95% CI)",
                 fontsize=13, fontweight="bold", y=1.02)

    out_path = os.path.join(OUT_DIR, "GROUP_task_duration_CMS_vs_Mirror.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    np.random.seed(42)
    print("Collecting durations...")
    df = collect_durations()
    print(f"  {len(df)} records collected")

    # Print summary table
    for section in ["reversing", "driving"]:
        unit = "s" if section == "reversing" else "min"
        div  = 1000 if section == "reversing" else 60000
        print(f"\n--- {section.capitalize()} ({unit}) ---")
        sub = df[df["section"] == section].copy()
        sub["dur"] = sub["duration_ms"] / div
        tbl = sub.groupby(["cond", "drive"])["dur"].agg(["mean", "std", "count"])
        print(tbl.to_string())

    plot_durations(df)
    print("\nDone.")
