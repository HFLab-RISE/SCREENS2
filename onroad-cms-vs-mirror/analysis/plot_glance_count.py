"""
Glance Count & Dwell Time per AoI — ET_EstimatedIntersection_ObjectIndex
Plot 1: Glance count (number of unbroken sequences at each AoI)
Plot 2: Dwell time (total seconds spent looking at each AoI)
Data recorded at ~60 Hz. NaN gaps < 5 samples (~83 ms) bridged over.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

COL = "ET_EstimatedIntersection_ObjectIndex"
SAMPLE_RATE_HZ = 60.0  # ~60 Hz sampling

# ── Drive configurations ────────────────────────────────────────────────────
drives = {
    "CMS Drive 1": {
        "raw_eeg": os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive1.csv"),
        "start_drive": 1117.9, "end_drive": 7269.3,
    },
    "CMS Drive 2": {
        "raw_eeg": os.path.join(base_dir, "CMS", "TP100-CMS-EEG-drive2.csv"),
        "start_drive": 749.7, "end_drive": 6638.4,
    },
    "Mirror Drive 1": {
        "raw_eeg": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive1.csv"),
        "start_drive": 1175.3, "end_drive": 7225.0,
    },
    "Mirror Drive 2": {
        "raw_eeg": os.path.join(base_dir, "Optical", "TP100-mirror-EEG-drive2.csv"),
        "start_drive": 360.0, "end_drive": 6169.4,
    },
}

# ── AoI label mappings ──────────────────────────────────────────────────────
aoi_labels_cms = {
    -1: "No AoI (-1)",
    1: "Left (class 2)", 2: "Left (class 4)", 3: "Instrument cluster",
    4: "SID", 5: "Buttons", 6: "Right (class 2)", 7: "Right (class 4)",
    8: "Class 5", 9: "Class 6",
}
aoi_labels_mirror = {
    -1: "No AoI (-1)",
    1: "Instrument cluster", 2: "SID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}

aoi_order = [
    "NaN (no data)",
    "No AoI (-1)",
    "Instrument cluster", "SID", "Buttons",
    "Left (class 2)", "Left (class 4)",
    "Right (class 2)", "Right (class 4)",
    "Class 5", "Class 6",
]

CMS_COLOR = "#E91E8C"      # pink
MIRROR_COLOR = "#FF8C00"    # orange

MIN_NAN_SAMPLES = 5  # ignore NaN gaps shorter than 5 samples (~83 ms at 60 Hz)


def count_glances_and_dwell(series, label_map):
    """Count glances and dwell time per AoI.
    Returns (glance_counts, dwell_samples) — both dicts {label: value}.
    dwell_samples = number of raw samples at each AoI (divide by 60 for seconds).
    NaN gaps < MIN_NAN_SAMPLES are bridged (don't break a glance)."""
    vals = series.values
    glances = {}
    dwell = {}
    prev = None
    nan_run = 0

    for v in vals:
        if pd.isna(v):
            nan_run += 1
            continue
        # Exiting a NaN run
        if nan_run > 0:
            if nan_run >= MIN_NAN_SAMPLES:
                glances["NaN (no data)"] = glances.get("NaN (no data)", 0) + 1
                dwell["NaN (no data)"] = dwell.get("NaN (no data)", 0) + nan_run
                prev = None  # long gap resets glance
            # Short NaN gaps: don't reset prev, don't count as NaN dwell
            nan_run = 0
        v_int = int(v)
        lbl = label_map.get(v_int, f"AoI {v_int}")
        dwell[lbl] = dwell.get(lbl, 0) + 1
        if v_int != prev:
            glances[lbl] = glances.get(lbl, 0) + 1
            prev = v_int

    # Handle trailing NaN run
    if nan_run >= MIN_NAN_SAMPLES:
        glances["NaN (no data)"] = glances.get("NaN (no data)", 0) + 1
        dwell["NaN (no data)"] = dwell.get("NaN (no data)", 0) + nan_run

    return glances, dwell


# ── Load and process ────────────────────────────────────────────────────────
glance_results = {}  # drive → {label: count}
dwell_results = {}   # drive → {label: samples}

for drive_name, cfg in drives.items():
    print(f"\n--- {drive_name} ---")

    header_row = 29
    with open(cfg["raw_eeg"], "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                header_row = i
                break

    raw = pd.read_csv(cfg["raw_eeg"], skiprows=header_row, low_memory=False,
                      usecols=["Timestamp", COL])
    raw["ts_sec"] = raw["Timestamp"] / 1000.0
    raw = raw[(raw["ts_sec"] >= cfg["start_drive"]) &
              (raw["ts_sec"] <= cfg["end_drive"])].copy()

    is_cms = "CMS" in drive_name
    label_map = aoi_labels_cms if is_cms else aoi_labels_mirror

    gc, dw = count_glances_and_dwell(raw[COL], label_map)

    glance_results[drive_name] = gc
    dwell_results[drive_name] = dw

    total_glances = sum(gc.values())
    total_dwell_s = sum(dw.values()) / SAMPLE_RATE_HZ
    drive_duration = cfg["end_drive"] - cfg["start_drive"]
    print(f"  Total glances: {total_glances}")
    print(f"  Total dwell time: {total_dwell_s:.1f} s / {drive_duration:.1f} s drive duration")
    for lbl in aoi_order:
        g = gc.get(lbl, 0)
        d = dw.get(lbl, 0) / SAMPLE_RATE_HZ
        if g > 0 or d > 0:
            print(f"    {lbl}: {g} glances, {d:.1f} s dwell")

# ═══════════════════════════════════════════════════════════════════════════
# Plot 1: Glance Count — all 4 drives
# ═══════════════════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(17, 8))
x = np.arange(len(aoi_order))
drive_names = list(drives.keys())
n = len(drive_names)
bw = 0.18
d_colors = [CMS_COLOR, "#C0157A", MIRROR_COLOR, "#CC7000"]

for i, dn in enumerate(drive_names):
    counts = [glance_results[dn].get(lbl, 0) for lbl in aoi_order]
    offset = (i - n / 2 + 0.5) * bw
    bars = ax1.bar(x + offset, counts, bw, label=dn,
                   color=d_colors[i], alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, c in zip(bars, counts):
        if c > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                     str(c), ha="center", va="bottom", fontsize=7, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(aoi_order, rotation=30, ha="right", fontsize=11)
ax1.set_ylabel("Number of Glances\n(1 glance = unbroken sequence at same AoI)", fontsize=12)
ax1.set_title(f"Glance Count — {COL}\n(NaN gaps < {MIN_NAN_SAMPLES} samples bridged)",
              fontsize=14, fontweight="bold")
ax1.legend(fontsize=10)
ax1.grid(axis="y", alpha=0.3)
ax1.set_axisbelow(True)
plt.tight_layout()

# ═══════════════════════════════════════════════════════════════════════════
# Plot 2: Dwell Time — all 4 drives
# ═══════════════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(17, 8))

for i, dn in enumerate(drive_names):
    dwell_s = [dwell_results[dn].get(lbl, 0) / SAMPLE_RATE_HZ for lbl in aoi_order]
    offset = (i - n / 2 + 0.5) * bw
    bars = ax2.bar(x + offset, dwell_s, bw, label=dn,
                   color=d_colors[i], alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, d in zip(bars, dwell_s):
        if d > 0.5:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{d:.0f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(aoi_order, rotation=30, ha="right", fontsize=11)
ax2.set_ylabel("Total Dwell Time (seconds)\n(sum of all time spent looking at each AoI)", fontsize=12)
ax2.set_title(f"Dwell Time — {COL}\n(NaN gaps < {MIN_NAN_SAMPLES} samples bridged)",
              fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.grid(axis="y", alpha=0.3)
ax2.set_axisbelow(True)
plt.tight_layout()

plt.show()
print("\nDone!")
