import os
import pandas as pd
import matplotlib.pyplot as plt

# Base directory
base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

# File paths and labels
files = {
    "CMS 1st 2hr": os.path.join(base_dir, "CMS", "CMS Mirror (1st 2hr).csv"),
    "CMS 2nd 2hr": os.path.join(base_dir, "CMS", "CMS Mirror (2nd 2hr).csv"),
    "Optical 1st 2hr": os.path.join(base_dir, "Optical", "Optical Mirror (1st 2hr).csv"),
    "Optical 2nd 2hr": os.path.join(base_dir, "Optical", "Optical Mirror (2nd 2hr).csv"),
}

# Colors and styles - CMS purple, Optical orange
styles = {
    "CMS 1st 2hr":     {"color": "#7b2d8e", "linestyle": "-"},
    "CMS 2nd 2hr":     {"color": "#7b2d8e", "linestyle": "--"},
    "Optical 1st 2hr": {"color": "#e67e22", "linestyle": "-"},
    "Optical 2nd 2hr": {"color": "#e67e22", "linestyle": "--"},
}

# Load all data, each row = 10 seconds, time starts at 0
data = {}
for label, path in files.items():
    df = pd.read_csv(path).reset_index(drop=True)
    df["time"] = df.index * 10  # each row = 10 seconds
    data[label] = df

# Create figure with 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Mental Workload Comparison: CMS vs Optical (All Data)", fontsize=14, fontweight="bold")

# 1) Line chart
ax1 = axes[0]
for label, df in data.items():
    ax1.plot(df["time"], df["mental_workload"],
             color=styles[label]["color"],
             linestyle=styles[label]["linestyle"],
             linewidth=1, label=label, alpha=0.8)
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Mental Workload")
ax1.set_title("Line Chart")
ax1.set_ylim(-0.05, 1.05)
ax1.set_yticks([0, 0.5, 1])
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# 2) Bar chart (mean workload)
ax2 = axes[1]
bar_labels = list(data.keys())
means = [data[l]["mental_workload"].mean() for l in bar_labels]
colors = [styles[l]["color"] for l in bar_labels]
hatches = [None, "//", None, "//"]
bars = ax2.bar(bar_labels, means, color=colors, edgecolor="black", linewidth=0.5)
for bar, hatch in zip(bars, hatches):
    if hatch:
        bar.set_hatch(hatch)
ax2.set_ylabel("Mean Mental Workload")
ax2.set_title("Bar Chart (Mean)")
ax2.set_ylim(0, 1)
ax2.set_yticks([0, 0.5, 1])
ax2.tick_params(axis="x", rotation=20)
ax2.grid(True, alpha=0.3, axis="y")

# 3) Box plot
ax3 = axes[2]
box_data = [data[l]["mental_workload"].dropna().values for l in bar_labels]
bp = ax3.boxplot(box_data, tick_labels=bar_labels, patch_artist=True)
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax3.set_ylabel("Mental Workload")
ax3.set_title("Box Plot (Distribution)")
ax3.set_ylim(-0.05, 1.05)
ax3.set_yticks([0, 0.5, 1])
ax3.tick_params(axis="x", rotation=20)
ax3.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
save_path = os.path.join(base_dir, "mental_workload_comparison_all.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to: {save_path}")
plt.show()
