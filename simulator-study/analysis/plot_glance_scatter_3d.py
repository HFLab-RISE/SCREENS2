"""
plot_glance_scatter_3d.py
3-D glance-position scatter showing WHERE in the simulator cab participants
looked, combining direction and depth in one view.

Axes:
  X  =  GazeDirection X (head frame, rotated ~9° CW to level left/right screens)
  Y  =  GazeDirection Y (head frame, same rotation)
  Z  =  ET_Distance3D   (metres from eyes to binocular vergence point)

Each dot = one glance (gap-fill ≤ 100 ms, minimum duration ≥ 150 ms).
Dot size encodes glance duration; colour encodes AOI.

Outputs per TP (saved in TP data/Simplified/<TP>/):
  <TP>_glance_scatter_3d.png   – 3-D scatter, one panel per condition
  <TP>_depth_by_aoi.png        – violin / box plot of Distance3D per AOI

Usage:
    python plot_glance_scatter_3d.py
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 – registers 3d projection

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE     = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR = os.path.join(BASE, "TP data", "Simplified")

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
    -1: "Unclassified",
    1:  "Center screen",
    2:  "Left screen",
    3:  "Right screen",
    4:  "DD",
    5:  "CID",
    6:  "Left mirror",
    7:  "Right mirror",
}
AOI_IDS = [1, 2, 3, 4, 5, 6, 7]

AOI_COLORS = {
    -1: "#aaaaaa",
    1:  "#1f77b4",
    2:  "#ff7f0e",
    3:  "#2ca02c",
    4:  "#d62728",
    5:  "#9467bd",
    6:  "#8c564b",
    7:  "#e377c2",
}

GAP_FILL_MS = 100
MIN_DUR_MS  = 150
MIN_LEFT_SAMPLES = 50   # sessions need this many left-screen samples to anchor rotation

# 3-D view angles — driver's-eye perspective:
#   camera sits at small Distance3D (near the driver's eyes) and looks into
#   the cockpit along the +Y axis (matplotlib Y = Distance3D).
#   azim=270 puts the camera on the -Y side, elev=12 gives a slight
#   downward look matching a driver's natural head position.
ELEV = 12
AZIM = 270

# ---------------------------------------------------------------------------
# Rotation (same logic as plot_gaze_distribution.py — recomputed here so
# this script runs stand-alone without importing the other module)
# ---------------------------------------------------------------------------
def rotate_gaze(xs, ys, angle_deg):
    alpha = np.radians(-angle_deg)
    return (xs * np.cos(alpha) - ys * np.sin(alpha),
            xs * np.sin(alpha) + ys * np.cos(alpha))


def _load_centroids():
    """Pool AOI-2 and AOI-3 samples across all sessions to fit rotation."""
    left_xs, left_ys, right_xs, right_ys = [], [], [], []
    for tp, sessions in ALL_SESSIONS.items():
        for tp_folder, fname, _ in sessions:
            fp = os.path.join(SIMP_DIR, tp_folder, fname)
            if not os.path.exists(fp):
                continue
            a2x, a2y, a3x, a3y = [], [], [], []
            with open(fp, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        if float(row["ET_GazeDirectionQuality"]) <= 0:
                            continue
                        aoi = int(float(row["ET_IntersectionObjectIndex"]))
                        gx  = float(row["ET_GazeDirectionX"])
                        gy  = float(row["ET_GazeDirectionY"])
                    except (ValueError, KeyError):
                        continue
                    if aoi == 2:
                        a2x.append(gx); a2y.append(gy)
                    elif aoi == 3:
                        a3x.append(gx); a3y.append(gy)
            if len(a2x) >= MIN_LEFT_SAMPLES:
                left_xs.extend(a2x); left_ys.extend(a2y)
            right_xs.extend(a3x); right_ys.extend(a3y)
    return left_xs, left_ys, right_xs, right_ys


def compute_alignment_rotation():
    lx, ly, rx, ry = _load_centroids()
    if not lx or not rx:
        print("  WARNING: not enough data for rotation; using 0°")
        return 0.0
    angle = np.degrees(np.arctan2(
        np.median(ry) - np.median(ly),
        np.median(rx) - np.median(lx)
    ))
    print(f"  Rotation: {-angle:.2f}° CW  "
          f"(left centroid ({np.median(lx):.3f},{np.median(ly):.3f})  "
          f"right ({np.median(rx):.3f},{np.median(ry):.3f}))")
    return angle


# ---------------------------------------------------------------------------
# Glance detection (same algorithm as plot_gaze_distribution.py,
# extended to also collect Distance3D per glance)
# ---------------------------------------------------------------------------
def detect_glances_3d(filepath, gap_fill_ms=GAP_FILL_MS, min_dur_ms=MIN_DUR_MS):
    """
    Returns list of dicts:
        aoi, mean_x, mean_y, mean_dist3d, duration_ms, n_samples
    Uses ET_IntersectionObjectIndex for AOI membership and
    ET_Distance3D for the depth value.
    """
    ts_arr, aoi_arr, gx_arr, gy_arr, d3_arr = [], [], [], [], []

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if float(row["ET_GazeDirectionQuality"]) <= 0:
                    continue
                ts_arr.append(float(row["Timestamp_ms"]))
                aoi_arr.append(int(float(row["ET_IntersectionObjectIndex"])))
                gx_arr.append(float(row["ET_GazeDirectionX"]))
                gy_arr.append(float(row["ET_GazeDirectionY"]))
                d_str = row.get("ET_Distance3D", "")
                d3_arr.append(float(d_str) if d_str and d_str not in ("NaN", "nan", "") else np.nan)
            except (ValueError, KeyError):
                continue

    if not ts_arr:
        return []

    ts_arr  = np.array(ts_arr,  dtype=float)
    aoi_arr = np.array(aoi_arr, dtype=int)
    gx_arr  = np.array(gx_arr,  dtype=float)
    gy_arr  = np.array(gy_arr,  dtype=float)
    d3_arr  = np.array(d3_arr,  dtype=float)
    n       = len(ts_arr)

    glances = []

    for target in AOI_IDS + [-1]:
        in_aoi = (aoi_arr == target)

        # Find raw consecutive in-AOI runs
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

        # Merge gaps <= gap_fill_ms
        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            if ts_arr[s] - ts_arr[merged[-1][1]] <= gap_fill_ms:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        for s, e in merged:
            dur = ts_arr[e] - ts_arr[s]
            if dur < min_dur_ms:
                continue
            mask   = in_aoi[s:e + 1]
            n_in   = int(np.sum(mask))
            if n_in == 0:
                continue
            d3_vals = d3_arr[s:e + 1][mask]
            valid_d = d3_vals[~np.isnan(d3_vals)]
            glances.append({
                "aoi":         target,
                "mean_x":      float(np.mean(gx_arr[s:e + 1][mask])),
                "mean_y":      float(np.mean(gy_arr[s:e + 1][mask])),
                "mean_dist3d": float(np.nanmean(d3_vals)) if len(valid_d) else np.nan,
                "duration_ms": float(dur),
                "n_samples":   n_in,
            })

    return glances


# ---------------------------------------------------------------------------
# 3-D scatter
# ---------------------------------------------------------------------------
def plot_3d_scatter(tp, sessions, out_dir, rot_deg=0.0):
    fig = plt.figure(figsize=(21, 7))
    fig.suptitle(
        f"{tp}  –  Glance positions: driver's-eye view  "
        f"(left/right = Gaze X, up/down = Gaze Y, depth = vergence distance)\n"
        f"gap-fill {GAP_FILL_MS} ms · min duration {MIN_DUR_MS} ms · "
        f"rotated {-rot_deg:.1f}°CW",
        fontsize=11, y=1.01
    )

    for panel_i, (tp_folder, fname, cond_label) in enumerate(sessions, start=1):
        ax = fig.add_subplot(1, 3, panel_i, projection="3d")
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        glances  = detect_glances_3d(filepath)

        by_aoi = {}
        for g in glances:
            by_aoi.setdefault(g["aoi"], []).append(g)

        # Plot each AOI
        for aoi_id in [-1] + AOI_IDS:
            gl = by_aoi.get(aoi_id, [])
            if not gl:
                continue
            xs   = np.array([g["mean_x"]      for g in gl])
            ys   = np.array([g["mean_y"]       for g in gl])
            zs   = np.array([g["mean_dist3d"]  for g in gl])
            durs = np.array([g["duration_ms"]  for g in gl])

            # Drop glances with missing depth
            valid = ~np.isnan(zs)
            xs, ys, zs, durs = xs[valid], ys[valid], zs[valid], durs[valid]
            if not len(xs):
                continue

            rx, ry = rotate_gaze(xs, ys, rot_deg)
            sz     = np.clip(durs * 0.06, 4, 80)
            alpha  = 0.55 if aoi_id != -1 else 0.25

            # Axis mapping for driver's-eye view:
            #   matplotlib X = GazeX (left/right)
            #   matplotlib Y = Distance3D (depth away from driver)
            #   matplotlib Z = GazeY (up/down)
            ax.scatter(rx, zs, ry,
                       c=AOI_COLORS[aoi_id], s=sz, alpha=alpha,
                       edgecolors="none", depthshade=True,
                       zorder=1 if aoi_id == -1 else 2)

        # Median depth lines (vertical guides per named AOI)
        for aoi_id in AOI_IDS:
            gl = by_aoi.get(aoi_id, [])
            if len(gl) < 3:
                continue
            xs = np.array([g["mean_x"]     for g in gl])
            ys = np.array([g["mean_y"]     for g in gl])
            zs = np.array([g["mean_dist3d"] for g in gl])
            valid = ~np.isnan(zs)
            if not np.any(valid):
                continue
            rx, ry = rotate_gaze(np.array([np.median(xs[valid])]),
                                 np.array([np.median(ys[valid])]), rot_deg)
            mz = np.median(zs[valid])
            ax.scatter(rx, [mz], ry, c=AOI_COLORS[aoi_id], s=120,
                       marker="D", edgecolors="black", linewidths=0.7,
                       depthshade=False, zorder=10)
            ax.text(rx[0], mz + 0.05, ry[0], AOI_NAMES[aoi_id],
                    fontsize=6, color="black", fontweight="bold",
                    ha="center", va="bottom")

        n_total = len(glances)
        ax.set_title(f"{cond_label}  ({n_total} glances)", fontsize=10)
        ax.set_xlabel("Gaze X  (← left | right →)", fontsize=7, labelpad=6)
        ax.set_ylabel("Distance (m)",               fontsize=7, labelpad=6)
        ax.set_zlabel("Gaze Y  (↓ down | up ↑)",   fontsize=7, labelpad=6)
        ax.tick_params(labelsize=6)
        ax.view_init(elev=ELEV, azim=AZIM)
        ax.set_box_aspect([1.6, 1.2, 0.5])   # wide × deep × short = cockpit shape

    # Shared legend
    patches = [mpatches.Patch(color=AOI_COLORS[a], label=AOI_NAMES[a])
               for a in AOI_IDS + [-1]]
    size_handles = [
        plt.scatter([], [], s=np.clip(d * 0.06, 4, 80),
                    c="grey", alpha=0.6, label=f"{d} ms")
        for d in [150, 300, 600, 1000]
    ]
    fig.legend(handles=patches + size_handles,
               loc="lower center", ncol=len(patches) + len(size_handles),
               fontsize=7.5, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.06),
               title="AOI colour  |  dot size = glance duration")

    out_path = os.path.join(out_dir, f"{tp}_glance_scatter_3d.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Depth violin plot — compact summary of Distance3D per AOI
# ---------------------------------------------------------------------------
def plot_depth_by_aoi(tp, sessions, out_dir):
    """
    For each condition: violin/strip of Distance3D values per AOI,
    showing the physical depth distribution of each named area in the cab.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f"{tp}  –  Vergence Distance per AOI  (ET_Distance3D)", fontsize=12)

    for ax, (tp_folder, fname, cond_label) in zip(axes, sessions):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        glances  = detect_glances_3d(filepath)

        by_aoi = {a: [] for a in AOI_IDS + [-1]}
        for g in glances:
            if not np.isnan(g["mean_dist3d"]):
                by_aoi[g["aoi"]].append(g["mean_dist3d"])

        plot_order = [a for a in AOI_IDS + [-1] if len(by_aoi[a]) >= 3]
        labels     = [AOI_NAMES[a] for a in plot_order]
        data       = [by_aoi[a]    for a in plot_order]
        colors     = [AOI_COLORS[a] for a in plot_order]

        parts = ax.violinplot(data, positions=range(len(plot_order)),
                              showmedians=True, showextrema=False)
        for i, (pc, col) in enumerate(zip(parts["bodies"], colors)):
            pc.set_facecolor(col)
            pc.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)

        # Overlay individual dots (jittered)
        rng = np.random.default_rng(42)
        for i, (vals, col) in enumerate(zip(data, colors)):
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals,
                       c=col, s=12, alpha=0.5, edgecolors="none", zorder=3)

        # Annotate median depth
        for i, vals in enumerate(data):
            med = np.median(vals)
            ax.text(i, med + 0.03, f"{med:.2f}m",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold")

        ax.set_xticks(range(len(plot_order)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(cond_label, fontsize=11)
        if ax is axes[0]:
            ax.set_ylabel("Vergence distance (m)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_facecolor("#f9f9f9")

    out_path = os.path.join(out_dir, f"{tp}_depth_by_aoi.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)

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
        plot_3d_scatter(tp, sessions, out_dir, rot_deg=rot_deg)
        plot_depth_by_aoi(tp, sessions, out_dir)

    print("\nDone.")
