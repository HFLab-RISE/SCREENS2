import os
import pandas as pd
import matplotlib.pyplot as plt

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# Drive 2 only: CMS and Mirror
files = {
    "CMS":    os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
    "Mirror": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
}

# Colors and styles
colors = {
    "CMS":    "#e91e78",
    "Mirror": "#e67e22",
}
line_styles = {
    "CMS":    {"linestyle": "-",  "marker": None},
    "Mirror": {"linestyle": "--", "marker": None},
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

# Load data, convert window to minutes from start
data = {}
for label, path in files.items():
    df = pd.read_csv(path)
    df["time_min"] = (df["window"] - df["window"].min()) / 60
    data[label] = df

# Reversing window ranges (Drive 2)
rev_windows = {
    "CMS":    6580,
    "Mirror": 6020,
}

# Actual EEG-measured reversing durations (seconds)
rev_durations = {"CMS": 81, "Mirror": 37}

# --- Plot ---
fig, axes = plt.subplots(7, 1, figsize=(16, 32), sharex=False)

for i, (ax, (metric, ylabel)) in enumerate(zip(axes, metrics)):
    for label, df in data.items():
        c = colors[label]
        ls = line_styles[label]
        ax.plot(df["time_min"], df[metric],
                color=c, linewidth=1.2, alpha=0.8,
                linestyle=ls["linestyle"],
                label=label if i == 0 else None)

    # Mark reversing events (once per subplot, not per label)
    for lbl in ["CMS", "Mirror"]:
        df_l = data[lbl]
        t_start = (rev_windows[lbl] - df_l["window"].min()) / 60
        t_end = t_start + rev_durations[lbl] / 60
        ax.axvspan(t_start, t_end, color=colors[lbl], alpha=0.15,
                   label=f"{lbl} reversing (~{rev_durations[lbl]}s)" if i == 0 else None)

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(True, alpha=0.3)

axes[0].legend(fontsize=10, loc="upper right", ncol=2)
fig.suptitle("Full Time-Series — EEG Metrics (Drive 2)", fontsize=20, fontweight="bold", y=0.995)
axes[-1].set_xlabel("Time from recording start (minutes)", fontsize=16)
axes[-1].tick_params(axis='x', labelsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.subplots_adjust(hspace=0.35)
save_path = os.path.join(base_dir, "full_timeseries.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
