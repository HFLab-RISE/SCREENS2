import os
import pandas as pd
import matplotlib.pyplot as plt

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# Drive 2 workload files only
files = {
    "CMS":    os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
    "Mirror": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
}

# Reversing window ranges (Drive 2)
rev_windows = {
    "CMS":    (6580, 6660),   # 9 steps = 80s
    "Mirror": (6020, 6060),   # 5 steps = 40s
}

# Actual EEG-measured reversing durations (seconds)
rev_durations = {"CMS": 81, "Mirror": 37}

# Colors - CMS pink, Mirror orange
colors = {"CMS": "#e91e78", "Mirror": "#e67e22"}

# Styles distinguishable in B/W: different markers, linestyles
line_styles = {
    "CMS":    {"linestyle": "-",  "marker": "o", "markersize": 5},
    "Mirror": {"linestyle": "--", "marker": "s", "markersize": 5},
}

# Metrics to plot
metrics = [
    ("mental_workload", "Mental Workload"),
    ("relaxation", "Relaxation"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
    ("motion_sickness", "Motion Sickness"),
]

# Load data, align t=0 to each condition's reversing start window
data = {}
for label, path in files.items():
    df = pd.read_csv(path)
    rev_start = rev_windows[label][0]
    # Time in minutes, with t=0 at the reversing start window
    df["time_min"] = (df["window"] - rev_start) / 60
    data[label] = df

# Two subplots: mental_workload and stress
fig, axes = plt.subplots(7, 1, figsize=(12, 24), sharex=True)

for i, (ax, (metric, ylabel)) in enumerate(zip(axes, metrics)):
    # Plot each condition in 3 segments: before, during, after reversing
    for label, df in [("CMS", data["CMS"]), ("Mirror", data["Mirror"])]:
        rev_start_min = 0
        rev_end_min = rev_durations[label] / 60  # Use actual EEG duration

        before = df[df["time_min"] <= rev_start_min]
        during = df[(df["time_min"] >= rev_start_min) & (df["time_min"] <= rev_end_min)]
        after = df[df["time_min"] >= rev_end_min]

        style = line_styles[label]
        c = colors[label]

        # Only add labels on the first subplot
        lbl = f"{label} condition" if i == 0 else None

        # Before: lighter
        ax.plot(before["time_min"], before[metric],
                color=c, linewidth=1.2, alpha=0.4,
                linestyle=style["linestyle"], marker=style["marker"], markersize=3)
        # During: thicker
        ax.plot(during["time_min"], during[metric],
                color=c, linewidth=3.5, alpha=1.0, label=lbl,
                linestyle=style["linestyle"], marker=style["marker"], markersize=6)
        # After: lighter
        ax.plot(after["time_min"], after[metric],
                color=c, linewidth=1.2, alpha=0.4,
                linestyle=style["linestyle"], marker=style["marker"], markersize=3)

    ax.axvspan(0, rev_durations["CMS"] / 60, color="#e91e78", alpha=0.15,
               label="CMS reversing time (~81s)" if i == 0 else None)
    ax.axvspan(0, rev_durations["Mirror"] / 60, color="#e67e22", alpha=0.15,
               label="Mirror reversing time (~37s)" if i == 0 else None)
    ax.axvline(x=0, color="black", linewidth=1, linestyle=":", alpha=0.6)

    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(True, alpha=0.3)

# Legend only on the top subplot, with longer handle lines
axes[0].legend(fontsize=9, loc="upper right", handlelength=3, numpoints=1)

axes[-1].set_xlabel("Time (minutes)", fontsize=13)
axes[-1].set_xlim(-20/60, 100/60)
axes[-1].set_xticks([0, 1])

plt.tight_layout()
plt.subplots_adjust(bottom=0.04)
save_path = os.path.join(base_dir, "mental_workload_line_only.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
