"""
Glance Duration per AoI -- All participants (TP1-TP10)
Uses ET_EstimatedIntersection_ObjectIndex.
START_DRIVE / END_DRIVE markers read automatically from each CSV.
Skips TP100 (pilot data).

Produces two scatter plots:
  1. Mean glance duration per AoI
  2. Median glance duration per AoI
"""
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

COL = "ET_EstimatedIntersection_ObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_NAN_SAMPLES = 5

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

aoi_order = [
    "Instrument cluster", "SID", "Buttons",
    "Left (class 2)", "Left (class 4)",
    "Right (class 2)", "Right (class 4)",
    "Class 5", "Class 6",
]

CMS_COLOR = "#E91E8C"
MIRROR_COLOR = "#FF8C00"


def compute_glance_durations(series, label_map):
    """Return dict {aoi_label: [duration_in_seconds, ...]} for all glances."""
    vals = series.values
    durations = {}  # label -> list of durations (in samples)
    prev = None
    run_len = 0
    nan_run = 0

    def flush(lbl, length):
        if lbl is not None and length > 0:
            durations.setdefault(lbl, []).append(length / SAMPLE_RATE_HZ * 1000.0)  # ms

    prev_int = None
    prev_lbl = None

    for v in vals:
        if pd.isna(v):
            nan_run += 1
            continue
        if nan_run > 0:
            if nan_run >= MIN_NAN_SAMPLES:
                # Meaningful gap -- flush current run
                flush(prev_lbl, run_len)
                prev_int = None
                prev_lbl = None
                run_len = 0
            nan_run = 0

        v_int = int(v)
        lbl = label_map.get(v_int, f"AoI {v_int}")
        if v_int == prev_int:
            run_len += 1
        else:
            flush(prev_lbl, run_len)
            prev_int = v_int
            prev_lbl = lbl
            run_len = 1

    # Flush last run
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
duration_results = {}  # name -> {aoi_label: [dur1, dur2, ...]}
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

    durations = compute_glance_durations(raw[COL], label_map)
    duration_results[name] = durations

    # Print summary
    for lbl in aoi_order:
        durs = durations.get(lbl, [])
        if durs:
            print(f"  {lbl}: {len(durs)} glances, "
                  f"mean={np.mean(durs):.1f}ms, median={np.median(durs):.1f}ms")

if skipped:
    print(f"\nSkipped: {skipped}")

# -- Aggregate per condition+drive --------------------------------------------
groups = ["CMS D1", "CMS D2", "Mirror D1", "Mirror D2"]
group_durations = {g: {} for g in groups}  # group -> {tp: {lbl: [dur1, dur2, ...]}}

for d in drives:
    name = d["name"]
    if name not in duration_results:
        continue
    tp = d["tp"]
    g = f"{d['condition']} D{d['drive']}"

    if tp not in group_durations[g]:
        group_durations[g][tp] = {lbl: [] for lbl in aoi_order}

    for lbl in aoi_order:
        group_durations[g][tp][lbl].extend(duration_results[name].get(lbl, []))

# Build mean and median arrays per TP
mean_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
median_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
tp_labels = {g: [] for g in groups}

for g in groups:
    for tp in sorted(group_durations[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        tp_labels[g].append(tp.replace("TP", ""))
        for lbl in aoi_order:
            durs = group_durations[g][tp].get(lbl, [])
            if durs:
                mean_arrays[g][lbl].append(np.mean(durs))
                median_arrays[g][lbl].append(np.median(durs))
            else:
                mean_arrays[g][lbl].append(np.nan)
                median_arrays[g][lbl].append(np.nan)

# -- Plotting -----------------------------------------------------------------
group_colors = [CMS_COLOR, "#C0157A", MIRROR_COLOR, "#CC7000"]
group_markers = ["o", "s", "o", "s"]

n_groups = len(groups)
n_aoi = len(aoi_order)
group_width = n_groups + 2.0
jitter_spread = 0.15


def scatter_with_labels(ax, data_arrays, tp_labs, ylabel, title):
    """Plot scatter with individual TP labels and mean markers."""
    for gi, g in enumerate(groups):
        n_tp = len(tp_labs[g])
        if n_tp == 0:
            continue
        for ai, lbl in enumerate(aoi_order):
            raw_vals = data_arrays[g][lbl]
            raw_tps = tp_labs[g]
            # Filter out NaN
            valid = [(v, t) for v, t in zip(raw_vals, raw_tps) if not np.isnan(v)]
            if not valid:
                continue
            vals = [v for v, _ in valid]
            tps = [t for _, t in valid]

            x_base = ai * group_width + gi
            np.random.seed(42 + gi * 100 + ai)
            x_jittered = x_base + np.random.uniform(-jitter_spread, jitter_spread, len(vals))

            ax.scatter(x_jittered, vals, color=group_colors[gi],
                       marker=group_markers[gi], s=50, alpha=0.7,
                       edgecolors="white", linewidth=0.5, zorder=3)

            for xi, yi, tp_num in zip(x_jittered, vals, tps):
                ax.annotate(tp_num, (xi, yi), fontsize=6, fontweight="bold",
                            color=group_colors[gi], ha="center", va="bottom",
                            xytext=(0, 4), textcoords="offset points", zorder=4)

            mean_val = np.mean(vals)
            ax.scatter(x_base, mean_val, color=group_colors[gi],
                       marker="D", s=100, edgecolors="black", linewidth=1.2,
                       zorder=5)

        ax.scatter([], [], color=group_colors[gi], marker=group_markers[gi],
                   s=50, edgecolors="white", label=f"{g} (n={n_tp})")

    ax.scatter([], [], color="gray", marker="D", s=100, edgecolors="black",
               linewidth=1.2, label="Mean")

    x_ticks = [i * group_width + (n_groups - 1) / 2 for i in range(n_aoi)]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(aoi_order, rotation=30, ha="right", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


# Plot 1: Mean glance duration
fig1, ax1 = plt.subplots(figsize=(18, 8))
scatter_with_labels(
    ax1, mean_arrays, tp_labels,
    ylabel="Mean Glance Duration per TP (ms)\n(average of all individual glance durations at each AoI)",
    title="Mean Glance Duration per AoI - CMS vs Mirror, Drive 1 vs Drive 2\n"
          "(TP1-TP10, individual TPs + grand mean)",
)
plt.tight_layout()

# Plot 2: Median glance duration
fig2, ax2 = plt.subplots(figsize=(18, 8))
scatter_with_labels(
    ax2, median_arrays, tp_labels,
    ylabel="Median Glance Duration per TP (ms)\n(median of all individual glance durations at each AoI)",
    title="Median Glance Duration per AoI - CMS vs Mirror, Drive 1 vs Drive 2\n"
          "(TP1-TP10, individual TPs + grand mean)",
)
plt.tight_layout()

plt.show()
print("\nDone!")
