"""
Glance metrics per AoI -- Mirrors only (Left/Right Class 2 & 4)
All participants (TP1-TP10).
Uses ET_EstimatedIntersection_ObjectIndex (estimated/smoothed).

Key differences from raw version:
  - NaN rows are skipped completely (not counted as samples)
  - Minimum glance duration threshold: 50 ms (3 samples at 60 Hz)
  - Glances shorter than 50 ms are discarded

Three plot types produced:
    Figure 1: Scatter plots (individual TPs + mean)
    Figure 2: Box plots
    Figure 3: Bar plots with SEM error bars

START_DRIVE / END_DRIVE markers read automatically from each CSV.
Skips TP100 (pilot data).
"""
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

COL = "ET_EstimatedIntersection_ObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_GLANCE_MS = 50.0  # minimum glance duration to count

# -- AoI label mappings ------------------------------------------------------
aoi_labels_cms = {
    -1: "No AoI (-1)",
    1: "Left (class 2)", 2: "Left (class 4)", 3: "Instrument cluster",
    4: "SID", 5: "Buttons", 6: "Right (class 2)", 7: "Right (class 4)",
    8: "Class 5", 9: "Class 6",
}
# TP2 CMS has its own layout (no class 4 AoIs)
aoi_labels_cms_tp2 = {
    -1: "No AoI (-1)",
    1: "Left (class 2)", 2: "Instrument cluster", 3: "SID",
    4: "Buttons", 5: "Right (class 2)", 6: "Class 5", 7: "Class 6",
}
aoi_labels_mirror = {
    -1: "No AoI (-1)",
    1: "Instrument cluster", 2: "SID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}

# Only mirrors
aoi_order = [
    "Left (class 2)", "Left (class 4)",
    "Right (class 2)", "Right (class 4)",
]

CMS_COLOR = "#E91E8C"
MIRROR_COLOR = "#FF8C00"


def compute_glance_info(series, label_map):
    """Return dict {aoi_label: [duration_in_ms, ...]} for all glances.

    - NaN values are skipped completely (do not count as samples).
    - Only non-NaN consecutive samples at the same AoI form a glance.
    - Glances shorter than MIN_GLANCE_MS are discarded.
    """
    vals = series.values
    durations = {}

    def flush(lbl, length):
        if lbl is not None and length > 0:
            dur_ms = length / SAMPLE_RATE_HZ * 1000.0
            if dur_ms >= MIN_GLANCE_MS:
                durations.setdefault(lbl, []).append(dur_ms)

    prev_int = None
    prev_lbl = None
    run_len = 0

    for v in vals:
        # Skip NaN completely -- don't break runs, don't count
        if pd.isna(v):
            continue

        v_int = int(v)
        lbl = label_map.get(v_int, f"AoI {v_int}")

        if v_int == prev_int:
            run_len += 1
        else:
            flush(prev_lbl, run_len)
            prev_int = v_int
            prev_lbl = lbl
            run_len = 1

    flush(prev_lbl, run_len)
    return durations


def find_header_row(path):
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    return 29


def find_drive_markers(path, header_row):
    df = pd.read_csv(path, skiprows=header_row, low_memory=False,
                     usecols=["Timestamp", "Event Label"])
    start = None
    end = None
    for marker, target in [("START_DRIVE", "start"), ("END_DRIVE", "end")]:
        rows = df[df["Event Label"].astype(str).str.contains(marker, na=False)]
        if len(rows) > 0:
            ts_s = rows["Timestamp"].values[0] / 1000.0
            if target == "start":
                start = ts_s
            else:
                end = ts_s
    return start, end


# -- Auto-discover TP1-TP10 CSV files ----------------------------------------
drives = []

cms_dir = os.path.join(base_dir, "CMS")
for f in sorted(glob.glob(os.path.join(cms_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    if "TP100" in fname:
        continue
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    drives.append({
        "name": f"{tp} CMS D{drive_num}",
        "tp": tp, "condition": "CMS", "drive": drive_num, "path": f,
    })

mirror_dir = os.path.join(base_dir, "Optical")
for f in sorted(glob.glob(os.path.join(mirror_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    if "TP100" in fname:
        continue
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    drives.append({
        "name": f"{tp} Mirror D{drive_num}",
        "tp": tp, "condition": "Mirror", "drive": drive_num, "path": f,
    })

print(f"Found {len(drives)} CSV files (TP1-TP10, excluding TP100)")

# -- Process each file -------------------------------------------------------
glance_results = {}  # name -> {aoi_label: [dur_ms, ...]}
skipped = []

for d in drives:
    name = d["name"]
    path = d["path"]
    is_cms = d["condition"] == "CMS"
    tp = d["tp"]
    if is_cms and tp == "TP2":
        label_map = aoi_labels_cms_tp2
    elif is_cms:
        label_map = aoi_labels_cms
    else:
        label_map = aoi_labels_mirror

    print(f"\n--- {name} ---")
    print(f"  File: {os.path.basename(path)}")

    header_row = find_header_row(path)
    start_s, end_s = find_drive_markers(path, header_row)

    if start_s is None or end_s is None:
        print(f"  WARNING: Missing START_DRIVE ({start_s}) or END_DRIVE ({end_s}) - SKIPPING")
        skipped.append(name)
        continue

    print(f"  START_DRIVE: {start_s:.1f} s, END_DRIVE: {end_s:.1f} s "
          f"(duration: {end_s - start_s:.0f} s = {(end_s - start_s) / 60:.1f} min)")

    df_check = pd.read_csv(path, skiprows=header_row, nrows=1, low_memory=False)
    if COL not in df_check.columns:
        print(f"  WARNING: Column {COL} not found - SKIPPING")
        skipped.append(name)
        continue

    raw = pd.read_csv(path, skiprows=header_row, low_memory=False,
                      usecols=["Timestamp", COL])
    raw["ts_sec"] = raw["Timestamp"] / 1000.0
    raw = raw[(raw["ts_sec"] >= start_s) & (raw["ts_sec"] <= end_s)].copy()

    durations = compute_glance_info(raw[COL], label_map)
    glance_results[name] = durations

    for lbl in aoi_order:
        durs = durations.get(lbl, [])
        if durs:
            print(f"  {lbl}: {len(durs)} glances (>={MIN_GLANCE_MS}ms), "
                  f"mean={np.mean(durs):.1f}ms, dwell={sum(durs)/1000.0:.1f}s")

if skipped:
    print(f"\nSkipped: {skipped}")

# -- Aggregate per condition+drive per TP ------------------------------------
groups = ["CMS D1", "Mirror D1", "CMS D2", "Mirror D2"]

# Per TP: store list of individual glance durations (ms) per AoI
group_glances = {g: {} for g in groups}  # g -> {tp -> {lbl -> [dur_ms, ...]}}

for d in drives:
    name = d["name"]
    if name not in glance_results:
        continue
    tp = d["tp"]
    g = f"{d['condition']} D{d['drive']}"

    if tp not in group_glances[g]:
        group_glances[g][tp] = {lbl: [] for lbl in aoi_order}

    for lbl in aoi_order:
        group_glances[g][tp][lbl].extend(glance_results[name].get(lbl, []))

# Build per-TP metric arrays
count_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
duration_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
dwell_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
tp_labels = {g: [] for g in groups}

for g in groups:
    for tp in sorted(group_glances[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        tp_labels[g].append(tp.replace("TP", ""))
        for lbl in aoi_order:
            durs = group_glances[g][tp].get(lbl, [])
            if durs:
                count_arrays[g][lbl].append(len(durs))
                duration_arrays[g][lbl].append(np.mean(durs))
                dwell_arrays[g][lbl].append(sum(durs) / 1000.0)  # ms -> s
            else:
                count_arrays[g][lbl].append(np.nan)
                duration_arrays[g][lbl].append(np.nan)
                dwell_arrays[g][lbl].append(np.nan)

# -- Shared plotting config --------------------------------------------------
group_colors = [CMS_COLOR, MIRROR_COLOR, "#C0157A", "#CC7000"]
group_markers = ["o", "o", "s", "s"]

n_groups = len(groups)
n_aoi = len(aoi_order)
group_width = n_groups + 2.0
jitter_spread = 0.15

SUPTITLE = (f"Estimated Eye-Tracking Data ({COL})\n"
            f"Left & Right Mirrors (Class 2 & 4) - TP1-TP10  |  "
            f"Min glance: {MIN_GLANCE_MS:.0f} ms, NaN skipped")

plot_configs = [
    ("Glance Count", count_arrays, "Count"),
    ("Mean Glance Duration", duration_arrays, "Duration (ms)"),
    ("Dwell Time", dwell_arrays, "Time (s)"),
]

# ============================================================================
# FIGURE 1 -- Scatter plots
# ============================================================================
fig1, axes1 = plt.subplots(1, 3, figsize=(22, 8))

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes1[plot_idx]

    for gi, g in enumerate(groups):
        n_tp = len(tp_labels[g])
        if n_tp == 0:
            continue
        for ai, lbl in enumerate(aoi_order):
            raw_vals = data_arrays[g][lbl]
            raw_tps = tp_labels[g]
            valid = [(v, t) for v, t in zip(raw_vals, raw_tps) if not np.isnan(v)]
            if not valid:
                continue
            vals = [v for v, _ in valid]
            tps = [t for _, t in valid]

            x_base = ai * group_width + gi
            np.random.seed(42 + gi * 100 + ai)
            x_jittered = x_base + np.random.uniform(-jitter_spread, jitter_spread, len(vals))

            ax.scatter(x_jittered, vals, color=group_colors[gi],
                       marker=group_markers[gi], s=60, alpha=0.45,
                       edgecolors="white", linewidth=0.5, zorder=3)

            for xi, yi, tp_num in zip(x_jittered, vals, tps):
                ax.annotate(tp_num, (xi, yi), fontsize=7, fontweight="bold",
                            color=group_colors[gi], ha="center", va="bottom",
                            xytext=(0, 4), textcoords="offset points", zorder=4,
                            alpha=0.6)

            mean_val = np.mean(vals)
            ax.scatter(x_base, mean_val, color=group_colors[gi],
                       marker="D", s=120, edgecolors="black", linewidth=1.2,
                       zorder=5)

        ax.scatter([], [], color=group_colors[gi], marker=group_markers[gi],
                   s=60, edgecolors="white", label=f"{g} (n={n_tp})")

    ax.scatter([], [], color="gray", marker="D", s=120, edgecolors="black",
               linewidth=1.2, label="Mean")

    x_ticks = [i * group_width + (n_groups - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(aoi_order, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig1.suptitle(SUPTITLE, fontsize=14, fontweight="bold", y=1.01)
fig1.canvas.manager.set_window_title("Scatter - Estimated mirrors")
plt.tight_layout()

# ============================================================================
# FIGURE 2 -- Box plots
# ============================================================================
fig2, axes2 = plt.subplots(1, 3, figsize=(22, 8))
box_width = 0.6

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes2[plot_idx]
    positions = []
    box_data = []
    box_colors = []

    for ai, lbl in enumerate(aoi_order):
        for gi, g in enumerate(groups):
            raw_vals = data_arrays[g][lbl]
            valid = [v for v in raw_vals if not np.isnan(v)]
            x_pos = ai * group_width + gi
            positions.append(x_pos)
            box_data.append(valid if valid else [])
            box_colors.append(group_colors[gi])

    bp = ax.boxplot(box_data, positions=positions, widths=box_width,
                    patch_artist=True, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="black",
                                   markeredgecolor="black", markersize=8),
                    medianprops=dict(color="black", linewidth=1.5),
                    flierprops=dict(markersize=4, alpha=0.5))

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    for gi, g in enumerate(groups):
        ax.plot([], [], color=group_colors[gi], linewidth=8, alpha=0.6,
                label=f"{g} (n={len(tp_labels[g])})")

    x_ticks = [i * group_width + (n_groups - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(aoi_order, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig2.suptitle(SUPTITLE, fontsize=14, fontweight="bold", y=1.01)
fig2.canvas.manager.set_window_title("Box - Estimated mirrors")
plt.tight_layout()

# ============================================================================
# FIGURE 3 -- Bar plots with SEM
# ============================================================================
fig3, axes3 = plt.subplots(1, 3, figsize=(22, 8))
bar_width = 0.7

for plot_idx, (title, data_arrays, ylabel) in enumerate(plot_configs):
    ax = axes3[plot_idx]

    for ai, lbl in enumerate(aoi_order):
        for gi, g in enumerate(groups):
            raw_vals = data_arrays[g][lbl]
            valid = [v for v in raw_vals if not np.isnan(v)]
            x_pos = ai * group_width + gi

            if valid:
                mean_val = np.mean(valid)
                sem_val = sp_stats.sem(valid) if len(valid) > 1 else 0
            else:
                mean_val = 0
                sem_val = 0

            ax.bar(x_pos, mean_val, width=bar_width, color=group_colors[gi],
                   alpha=0.6, edgecolor="white", linewidth=0.5)
            ax.errorbar(x_pos, mean_val, yerr=sem_val, fmt="none",
                        ecolor="black", capsize=4, linewidth=1.5, zorder=5)

    for gi, g in enumerate(groups):
        ax.bar([], [], color=group_colors[gi], alpha=0.6,
               label=f"{g} (n={len(tp_labels[g])})")

    x_ticks = [i * group_width + (n_groups - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(aoi_order, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(f"{ylabel} (mean +/- SEM)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

fig3.suptitle(SUPTITLE, fontsize=14, fontweight="bold", y=1.01)
fig3.canvas.manager.set_window_title("Bar+SEM - Estimated mirrors")
plt.tight_layout()

plt.show()
print("\nDone!")
