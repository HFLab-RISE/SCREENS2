"""
plot_gaze_distribution.py
Visualises where participants look, using GazeDirectionX/Y (head-frame unit
vector) from the simplified CSVs — ET_IntersectionObjectGazeX/Y are all zeros
and cannot be used.

AOI mapping  (ET_IntersectionObjectIndex):
    1 = CENTER SIM SCREEN
    2 = LEFT SIM SCREEN
    3 = RIGHT SIM SCREEN
    4 = DD  (Driver Display)
    5 = CID (Centre Information Display)
    6 = LEFT MIRROR
    7 = RIGHT MIRROR
   -1 = unclassified

Two PNG outputs per TP  (saved next to the simplified CSVs):
  <TP>_gaze_scatter.png   – 2D scatter in GazeDir-X/Y space per condition
  <TP>_aoi_proportions.png – % dwell time per AOI per condition (bar chart)

Usage:
    python plot_gaze_distribution.py
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")

# Each tuple: (tp_folder, filename, condition_label)
ALL_SESSIONS = {
    "TP1": [
        ("TP1", "001_TP1_ConceptB_260414_simplified.csv",  "Concept B"),
        ("TP1", "002_TP1_Baseline_260414_simplified.csv",  "Baseline"),
        ("TP1", "003_TP1_ConceptA_260414_simplified.csv",  "Concept A"),
    ],
    "TP3": [
        ("TP3", "001_TP3_conceptB_260415_simplified.csv",  "Concept B"),
        ("TP3", "002_TP3_baseline_260415_simplified.csv",  "Baseline"),
        ("TP3", "003_TP3_conceptA_260415_simplified.csv",  "Concept A"),
    ],
    "TP6": [
        ("TP6", "001_TP6_baseline_260416_simplified.csv",  "Baseline"),
        ("TP6", "002_TP6_conceptA_260416_simplified.csv",  "Concept A"),
        ("TP6", "003_TP6_conceptB_260414_simplified.csv",  "Concept B"),
    ],
}

AOI_NAMES = {
    1: "Center screen",
    2: "Left screen",
    3: "Right screen",
    4: "DD",
    5: "CID",
    6: "Left mirror",
    7: "Right mirror",
}
AOI_IDS = sorted(AOI_NAMES)   # [1..7]

# Colours per AOI — chosen for distinctness against dark/light backgrounds
AOI_COLORS = {
    1: "#1f77b4",   # blue       – center screen (dominant)
    2: "#ff7f0e",   # orange     – left screen
    3: "#2ca02c",   # green      – right screen
    4: "#d62728",   # red        – DD
    5: "#9467bd",   # purple     – CID
    6: "#8c564b",   # brown      – left mirror
    7: "#e377c2",   # pink       – right mirror
}

# Max points displayed per AOI in the scatter (keeps rendering fast)
SCATTER_MAX = 8_000

# Minimum left-screen samples a session must have to contribute to rotation fit
MIN_LEFT_SAMPLES = 50

# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def compute_alignment_rotation():
    """
    Pool AOI 2 (left screen) and AOI 3 (right screen) centroids across all
    sessions with enough left-screen data, and return the clockwise rotation
    angle (degrees) needed to place both screens at the same Y level.
    """
    left_xs, left_ys   = [], []
    right_xs, right_ys = [], []

    for tp, sessions in ALL_SESSIONS.items():
        for tp_folder, fname, _ in sessions:
            fp = os.path.join(SIMP_DIR, tp_folder, fname)
            if not os.path.exists(fp):
                continue
            data = load_gaze_data(fp)
            if len(data[2]["x"]) >= MIN_LEFT_SAMPLES:
                left_xs.extend(data[2]["x"].tolist())
                left_ys.extend(data[2]["y"].tolist())
            right_xs.extend(data[3]["x"].tolist())
            right_ys.extend(data[3]["y"].tolist())

    if not left_xs or not right_xs:
        print("  WARNING: not enough data for rotation estimate; using 0°")
        return 0.0

    lx, ly = np.median(left_xs), np.median(left_ys)
    rx, ry = np.median(right_xs), np.median(right_ys)

    # Angle the left→right vector makes with horizontal
    angle_deg = np.degrees(np.arctan2(ry - ly, rx - lx))
    print(f"  Alignment: left-screen centroid ({lx:.4f}, {ly:.4f})  n={len(left_xs)}")
    print(f"             right-screen centroid ({rx:.4f}, {ry:.4f})  n={len(right_xs)}")
    print(f"  Rotation applied: {-angle_deg:.2f}° (clockwise) to level left/right screens")
    return angle_deg   # caller applies -angle_deg (clockwise)


def rotate_gaze(xs, ys, angle_deg):
    """Rotate arrays (xs, ys) clockwise by angle_deg."""
    alpha = np.radians(-angle_deg)   # negative = clockwise
    xr = xs * np.cos(alpha) - ys * np.sin(alpha)
    yr = xs * np.sin(alpha) + ys * np.cos(alpha)
    return xr, yr


# ---------------------------------------------------------------------------
# Per-AOI glance detection
# ---------------------------------------------------------------------------
def detect_all_aoi_glances(filepath, gap_fill_ms=100, min_dur_ms=150):
    """
    Detect glances to each of the 7 named AOIs (plus unclassified = -1)
    using ET_IntersectionObjectIndex as the "in-AOI" criterion.

    Only quality > 0 rows are used.  Consecutive runs of the same AOI are
    merged when the gap between them is <= gap_fill_ms, then runs shorter
    than min_dur_ms are discarded.

    Returns a list of dicts:
        aoi          – ObjectIndex value (1-7, or -1 for unclassified)
        mean_x       – mean GazeDirectionX of in-AOI samples in the glance
        mean_y       – mean GazeDirectionY
        duration_ms  – ts[last_in_aoi] - ts[first_in_aoi] of the run
        n_samples    – number of in-AOI samples contributing
    """
    ts_arr, aoi_arr, gx_arr, gy_arr = [], [], [], []

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if float(row["ET_GazeDirectionQuality"]) <= 0:
                    continue
                ts_arr.append(float(row["Timestamp_ms"]))
                aoi_arr.append(int(float(row["ET_IntersectionObjectIndex"])))
                gx_arr.append(float(row["ET_GazeDirectionX"]))
                gy_arr.append(float(row["ET_GazeDirectionY"]))
            except (ValueError, KeyError):
                continue

    if not ts_arr:
        return []

    ts_arr  = np.array(ts_arr,  dtype=float)
    aoi_arr = np.array(aoi_arr, dtype=int)
    gx_arr  = np.array(gx_arr,  dtype=float)
    gy_arr  = np.array(gy_arr,  dtype=float)
    n       = len(ts_arr)

    glances = []

    for target in list(AOI_IDS) + [-1]:
        in_aoi = (aoi_arr == target)

        # Find raw consecutive in-AOI runs (indices into ts_arr etc.)
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j]:
                    j += 1
                raw_runs.append((i, j - 1))
                i = j
            else:
                i += 1

        if not raw_runs:
            continue

        # Merge adjacent runs where time gap <= gap_fill_ms
        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            gap = ts_arr[s] - ts_arr[merged[-1][1]]
            if gap <= gap_fill_ms:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        # Apply duration threshold; record surviving glances
        for s, e in merged:
            dur = ts_arr[e] - ts_arr[s]
            if dur < min_dur_ms:
                continue
            mask = in_aoi[s:e + 1]
            n_in = int(np.sum(mask))
            if n_in == 0:
                continue
            glances.append({
                "aoi":         target,
                "mean_x":      float(np.mean(gx_arr[s:e + 1][mask])),
                "mean_y":      float(np.mean(gy_arr[s:e + 1][mask])),
                "duration_ms": float(dur),
                "n_samples":   n_in,
            })

    return glances


# ---------------------------------------------------------------------------
# Glance scatter — one dot per glance, sized by duration
# ---------------------------------------------------------------------------
def plot_glance_scatter(tp, sessions, out_dir, rot_deg=0.0,
                        gap_fill_ms=100, min_dur_ms=150):
    rot_label = f"rotated {-rot_deg:.1f}°CW" if rot_deg != 0.0 else "raw head-frame"
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    fig.suptitle(
        f"{tp} – Glance Positions by AOI  "
        f"(gap-fill {gap_fill_ms} ms · min {min_dur_ms} ms · {rot_label})",
        fontsize=12, y=1.01
    )

    for ax, (tp_folder, fname, cond_label) in zip(axes, sessions):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        glances  = detect_all_aoi_glances(filepath, gap_fill_ms, min_dur_ms)

        ax.set_facecolor("#f5f5f5")
        ax.grid(True, alpha=0.4, color="white", linewidth=0.8)

        # Separate unclassified from named AOIs
        by_aoi = {a: [] for a in list(AOI_IDS) + [-1]}
        for g in glances:
            by_aoi[g["aoi"]].append(g)

        # Plot unclassified first (grey, behind named AOIs)
        uc = by_aoi[-1]
        if uc:
            xs = np.array([g["mean_x"] for g in uc])
            ys = np.array([g["mean_y"] for g in uc])
            sz = np.clip([g["duration_ms"] * 0.06 for g in uc], 4, 60)
            rx, ry = rotate_gaze(xs, ys, rot_deg)
            ax.scatter(rx, ry, c="#aaaaaa", s=sz, alpha=0.45,
                       linewidths=0, zorder=2, label=f"Unclassified ({len(uc)})")

        # Named AOIs
        for aoi_id in AOI_IDS:
            gl = by_aoi[aoi_id]
            if not gl:
                continue
            xs = np.array([g["mean_x"] for g in gl])
            ys = np.array([g["mean_y"] for g in gl])
            sz = np.clip([g["duration_ms"] * 0.06 for g in gl], 4, 60)
            rx, ry = rotate_gaze(xs, ys, rot_deg)
            ax.scatter(rx, ry, c=AOI_COLORS[aoi_id], s=sz, alpha=0.65,
                       edgecolors="white", linewidths=0.3,
                       zorder=3 + aoi_id)

        # Centroid crosses for each named AOI with enough glances
        for aoi_id in AOI_IDS:
            gl = by_aoi[aoi_id]
            if len(gl) < 3:
                continue
            xs = np.array([g["mean_x"] for g in gl])
            ys = np.array([g["mean_y"] for g in gl])
            cx, cy = rotate_gaze(np.array([np.median(xs)]),
                                 np.array([np.median(ys)]), rot_deg)
            ax.scatter(cx, cy, c=AOI_COLORS[aoi_id], s=130,
                       marker="D", edgecolors="black", linewidths=0.9, zorder=10)
            ax.text(cx[0], cy[0] + 0.025, AOI_NAMES[aoi_id],
                    fontsize=6.5, color="black", ha="center", va="bottom",
                    fontweight="bold", zorder=11)

        total_glances = len(glances)
        named_glances = sum(len(by_aoi[a]) for a in AOI_IDS)
        ax.set_title(cond_label, fontsize=11)
        ax.set_xlabel("Gaze X  (← left | right →)", fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("Gaze Y  (↓ down | up ↑)", fontsize=8)
        ax.axhline(0, color="#999999", linewidth=0.6, linestyle="--")
        ax.axvline(0, color="#999999", linewidth=0.6, linestyle="--")
        ax.tick_params(labelsize=7)

        ax.text(0.02, 0.98,
                f"{total_glances} glances total\n{named_glances} to named AOIs",
                transform=ax.transAxes, fontsize=7, va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

    # Legend: AOI colours + size guide
    patches = [mpatches.Patch(color=AOI_COLORS[a], label=AOI_NAMES[a])
               for a in AOI_IDS]
    patches.append(mpatches.Patch(color="#aaaaaa", label="Unclassified"))
    size_handles = [
        plt.scatter([], [], s=np.clip(d * 0.06, 4, 60), c="grey",
                    alpha=0.6, label=f"{d} ms")
        for d in [150, 300, 600, 1000]
    ]
    fig.legend(handles=patches + size_handles,
               loc="lower center", ncol=len(patches) + len(size_handles),
               fontsize=7.5, framealpha=0.9, bbox_to_anchor=(0.5, -0.07),
               title="AOI colour  |  dot size = glance duration")

    out_path = os.path.join(out_dir, f"{tp}_glance_scatter.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_gaze_data(filepath):
    """
    Return dict: aoi_id -> {'x': np.ndarray, 'y': np.ndarray}
    Only rows with GazeDirectionQuality > 0 are included.
    Rows with ObjectIndex outside 1-7 (e.g. -1) go to key 0 (unclassified).
    Also returns counts dict for proportion chart.
    """
    data = {k: {"x": [], "y": []} for k in ([0] + AOI_IDS)}

    with open(filepath, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                qual = float(row["ET_GazeDirectionQuality"])
            except (ValueError, KeyError):
                continue
            if qual <= 0:
                continue
            try:
                gx = float(row["ET_GazeDirectionX"])
                gy = float(row["ET_GazeDirectionY"])
            except (ValueError, KeyError):
                continue
            try:
                aoi = int(float(row["ET_IntersectionObjectIndex"]))
            except (ValueError, KeyError):
                aoi = 0
            if aoi not in data:
                aoi = 0
            data[aoi]["x"].append(gx)
            data[aoi]["y"].append(gy)

    # Convert to arrays
    for k in data:
        data[k]["x"] = np.array(data[k]["x"])
        data[k]["y"] = np.array(data[k]["y"])

    return data


def aoi_counts(data):
    """Return dict {aoi_id: count} for AOI IDs 1-7 and total valid rows."""
    counts = {k: len(data[k]["x"]) for k in AOI_IDS}
    total  = sum(len(data[k]["x"]) for k in data)
    return counts, total


# ---------------------------------------------------------------------------
# Scatter plot — one per TP
# ---------------------------------------------------------------------------
def plot_scatter(tp, sessions, out_dir, rot_deg=0.0):
    rot_label = f"rotated {-rot_deg:.1f}°CW" if rot_deg != 0.0 else "raw head-frame"
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    fig.suptitle(
        f"{tp} – Gaze Direction Distribution by AOI  ({rot_label})",
        fontsize=13, y=1.01
    )

    for ax, (tp_folder, fname, cond_label) in zip(axes, sessions):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        data = load_gaze_data(filepath)
        counts, total = aoi_counts(data)

        ax.set_facecolor("#1a1a2e")   # dark background – gaze dots pop

        # Unclassified first (grey, very faint background layer)
        uc = data[0]
        if len(uc["x"]):
            n = min(SCATTER_MAX, len(uc["x"]))
            idx = np.random.choice(len(uc["x"]), n, replace=False)
            rx, ry = rotate_gaze(uc["x"][idx], uc["y"][idx], rot_deg)
            ax.scatter(rx, ry, c="#555555", s=1, alpha=0.15, linewidths=0, zorder=1)

        # Classified AOIs — subsample large classes for rendering speed
        for aoi_id in AOI_IDS:
            xy = data[aoi_id]
            if not len(xy["x"]):
                continue
            n = min(SCATTER_MAX, len(xy["x"]))
            idx = np.random.choice(len(xy["x"]), n, replace=False)
            frac = counts[aoi_id] / max(total, 1)
            alpha = max(0.05, min(0.6, 0.15 / max(frac, 0.01)))
            alpha = min(alpha, 0.7)
            rx, ry = rotate_gaze(xy["x"][idx], xy["y"][idx], rot_deg)
            ax.scatter(rx, ry, c=AOI_COLORS[aoi_id], s=2, alpha=alpha,
                       linewidths=0, zorder=2 + aoi_id)

        # Centroid markers for each AOI
        for aoi_id in AOI_IDS:
            xy = data[aoi_id]
            if len(xy["x"]) < 5:
                continue
            cx, cy = rotate_gaze(
                np.array([np.median(xy["x"])]),
                np.array([np.median(xy["y"])]),
                rot_deg
            )
            ax.scatter(cx, cy, c=AOI_COLORS[aoi_id], s=120,
                       marker="D", edgecolors="white", linewidths=0.8, zorder=10)
            ax.text(cx[0], cy[0] + 0.025, AOI_NAMES[aoi_id],
                    fontsize=6.5, color="white", ha="center", va="bottom",
                    fontweight="bold", zorder=11)

        ax.set_title(cond_label, fontsize=11, color="black")
        ax.set_xlabel("Gaze X  (← left | right →)", fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("Gaze Y  (↓ down | up ↑)", fontsize=8)
        ax.axhline(0, color="#666666", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="#666666", linewidth=0.5, linestyle="--")
        ax.tick_params(colors="black", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")

        n_valid = sum(counts.values())
        ax.text(0.99, 0.01, f"n = {n_valid:,} valid",
                transform=ax.transAxes, fontsize=7, color="white",
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="#333333", alpha=0.7))

    patches = [mpatches.Patch(color=AOI_COLORS[a], label=AOI_NAMES[a])
               for a in AOI_IDS]
    fig.legend(handles=patches, loc="lower center", ncol=len(patches),
               fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.06))

    out_path = os.path.join(out_dir, f"{tp}_gaze_scatter.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# AOI proportion bar chart — one per TP
# ---------------------------------------------------------------------------
def plot_proportions(tp, sessions, out_dir):
    # Build data: conditions × AOIs
    cond_labels = []
    cond_fracs  = []   # list of {aoi_id: fraction} per condition

    for tp_folder, fname, cond_label in sessions:
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        data = load_gaze_data(filepath)
        counts, total = aoi_counts(data)
        n_valid = sum(counts.values())
        fracs = {a: (counts[a] / n_valid * 100) if n_valid else 0 for a in AOI_IDS}
        cond_labels.append(cond_label)
        cond_fracs.append(fracs)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f"{tp} – AOI Dwell-Time Proportions (valid gaze only)", fontsize=13)

    for ax, cond_label, fracs in zip(axes, cond_labels, cond_fracs):
        names = [AOI_NAMES[a] for a in AOI_IDS]
        vals  = [fracs[a] for a in AOI_IDS]
        colors = [AOI_COLORS[a] for a in AOI_IDS]
        bars = ax.bar(names, vals, color=colors, edgecolor="white",
                      linewidth=0.7, width=0.6)
        for bar, val in zip(bars, vals):
            if val >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{val:.1f}%", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold")
        ax.set_title(cond_label, fontsize=11)
        ax.set_xlabel("AOI", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("% of valid gaze samples", fontsize=9)
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_facecolor("#f8f8f8")

    out_path = os.path.join(out_dir, f"{tp}_aoi_proportions.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# 2D density (hexbin) per AOI — small-multiples across all AOIs, one session
# ---------------------------------------------------------------------------
def plot_hexbin_per_aoi(tp, sessions, out_dir, rot_deg=0.0):
    """
    For each condition: 7 hexbin panels (one per AOI), showing gaze density
    within that AOI only.  Useful for seeing spatial sub-structure within AOIs.
    """
    for tp_folder, fname, cond_label in sessions:
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        data = load_gaze_data(filepath)

        active = [a for a in AOI_IDS if len(data[a]["x"]) >= 30]
        if not active:
            continue

        ncols = min(4, len(active))
        nrows = (len(active) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.5 * ncols, 4 * nrows),
                                 squeeze=False)
        fig.suptitle(f"{tp} – {cond_label}: Gaze Density per AOI", fontsize=12)

        ax_flat = axes.flatten()
        for panel_i, aoi_id in enumerate(active):
            ax = ax_flat[panel_i]
            xy = data[aoi_id]
            rx, ry = rotate_gaze(xy["x"], xy["y"], rot_deg)
            n = len(rx)
            gridsize = max(12, min(30, int(np.sqrt(n / 10))))
            hb = ax.hexbin(rx, ry, gridsize=gridsize, cmap="YlOrRd", mincnt=1)
            ax.set_title(f"{AOI_NAMES[aoi_id]}  (n={n:,})", fontsize=9)
            ax.set_xlabel("Gaze X", fontsize=7)
            ax.set_ylabel("Gaze Y", fontsize=7)
            ax.axhline(0, color="#aaaaaa", linewidth=0.5)
            ax.axvline(0, color="#aaaaaa", linewidth=0.5)
            plt.colorbar(hb, ax=ax, label="count", shrink=0.8)

        for panel_i in range(len(active), len(ax_flat)):
            ax_flat[panel_i].set_visible(False)

        safe_cond = cond_label.lower().replace(" ", "_")
        out_path = os.path.join(out_dir,
                                f"{tp}_{safe_cond}_gaze_hexbin_per_aoi.png")
        fig.tight_layout()
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Summary figure: all TPs × all conditions, AOI proportions heatmap
# ---------------------------------------------------------------------------
def plot_summary_heatmap(out_dir):
    """
    Single heatmap: rows = sessions (TP × condition), cols = AOIs,
    cells = % dwell time.  Good for cross-participant comparison.
    """
    row_labels = []
    matrix = []

    for tp, sessions in sorted(ALL_SESSIONS.items()):
        for tp_folder, fname, cond_label in sessions:
            filepath = os.path.join(SIMP_DIR, tp_folder, fname)
            if not os.path.exists(filepath):
                continue
            data = load_gaze_data(filepath)
            counts, _ = aoi_counts(data)
            n_valid = sum(counts.values())
            row = [(counts[a] / n_valid * 100) if n_valid else 0 for a in AOI_IDS]
            matrix.append(row)
            row_labels.append(f"{tp} – {cond_label}")

    if not matrix:
        return

    matrix = np.array(matrix)
    col_labels = [AOI_NAMES[a] for a in AOI_IDS]

    fig, ax = plt.subplots(figsize=(12, max(4, 0.55 * len(row_labels))))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title("AOI Dwell-Time (% of valid gaze) — all sessions", fontsize=12)

    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            txt_color = "white" if val > 55 else "black"
            ax.text(c, r, f"{val:.1f}", ha="center", va="center",
                    fontsize=7.5, color=txt_color, fontweight="bold")

    plt.colorbar(im, ax=ax, label="% dwell time", shrink=0.8)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "ALL_aoi_dwell_heatmap.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)   # reproducible subsampling

    print("=== Computing alignment rotation ===")
    rot_deg = compute_alignment_rotation()

    for tp, sessions in sorted(ALL_SESSIONS.items()):
        out_dir = os.path.join(SIMP_DIR, tp)
        os.makedirs(out_dir, exist_ok=True)

        files_ok = all(
            os.path.exists(os.path.join(SIMP_DIR, tp_folder, fname))
            for tp_folder, fname, _ in sessions
        )
        if not files_ok:
            print(f"Skipping {tp}: one or more simplified CSVs not found")
            continue

        print(f"\n=== {tp} ===")
        plot_scatter(tp, sessions, out_dir, rot_deg=rot_deg)
        plot_glance_scatter(tp, sessions, out_dir, rot_deg=rot_deg,
                            gap_fill_ms=100, min_dur_ms=150)
        plot_proportions(tp, sessions, out_dir)
        plot_hexbin_per_aoi(tp, sessions, out_dir, rot_deg=rot_deg)

    # Cross-participant summary heatmap (saved at Simplified root)
    print("\n=== Summary heatmap ===")
    plot_summary_heatmap(SIMP_DIR)

    print("\nDone.")
