import os
import pandas as pd
import matplotlib.pyplot as plt

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# Mirror only: Drive 1 and Drive 2
files = {
    "Mirror Drive 1": os.path.join(base_dir, "Optical", "Optical Mirror (1st 2hr).csv"),
    "Mirror Drive 2": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
}

# Colors and styles
colors = {
    "Mirror Drive 1": "#e67e22",
    "Mirror Drive 2": "#a85c1b",
}
line_styles = {
    "Mirror Drive 1": {"linestyle": "-",  "marker": None},
    "Mirror Drive 2": {"linestyle": "--", "marker": None},
}

# Metrics to plot
metrics = [
    ("mental_workload", "Mental Workload"),
    ("attention", "Attention"),
    ("vigilance", "Vigilance"),
    ("stress", "Stress"),
    ("drowsiness", "Drowsiness"),
]

# END_DRIVE window cutoffs
end_drive_window = {
    "Mirror Drive 1": 6500,
    "Mirror Drive 2": 5900,
}

# Load data, trim at END_DRIVE, convert window to minutes
data = {}
for label, path in files.items():
    df = pd.read_csv(path)
    cutoff = end_drive_window[label]
    if cutoff is not None:
        df = df[df["window"] <= cutoff].copy()
    df["time_min"] = (df["window"] - df["window"].min()) / 60
    data[label] = df

# Reversing window ranges (start window) and durations per drive
rev_info = {
    "Mirror Drive 1": {"start": 6610, "duration": 40},   # window-based: 6610-6650
    "Mirror Drive 2": {"start": 6020, "duration": 37},    # EEG-measured: 37s
}

# --- Plot ---
fig, axes = plt.subplots(5, 1, figsize=(16, 24), sharex=False)

for i, (ax, (metric, ylabel)) in enumerate(zip(axes, metrics)):
    for label, df in data.items():
        c = colors[label]
        ls = line_styles[label]
        ax.plot(df["time_min"], df[metric],
                color=c, linewidth=1.2, alpha=0.8,
                linestyle=ls["linestyle"],
                label=label if i == 0 else None)

    # Mark reversing events (only if they fall within the trimmed data)
    for lbl in rev_info:
        df_l = data[lbl]
        info = rev_info[lbl]
        # Check if reversing start falls within the data range
        if info["start"] <= df_l["window"].max():
            t_start = (info["start"] - df_l["window"].min()) / 60
            t_end = t_start + info["duration"] / 60
            ax.axvspan(t_start, t_end, color=colors[lbl], alpha=0.15,
                       label=f"{lbl} reversing (~{info['duration']}s)" if i == 0 else None)

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(True, alpha=0.3)

axes[0].legend(fontsize=10, loc="upper right", ncol=2)
fig.suptitle("Full Time-Series — EEG Metrics (Mirror, Drive 1 & 2) — Trimmed at END_DRIVE", fontsize=20, fontweight="bold", y=0.995)
axes[-1].set_xlabel("Time from recording start (minutes)", fontsize=16)
axes[-1].tick_params(axis='x', labelsize=13)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.subplots_adjust(hspace=0.35)
save_path = os.path.join(base_dir, "full_timeseries_mirror_enddrive.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
