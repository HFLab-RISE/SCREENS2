"""
plot_gaze_raw_risky.py

Raw ET gaze sample scatter for RISKY intersection segments (group level).
One dot per sample, coloured by AOI.  Density reveals where gaze concentrated.

Layout: 3 conditions (rows) x 3 phases (columns) = 9 panels.
Output: TP data/Simplified/GROUP_gaze_raw_risky.png
"""

import csv
import os
import re
import numpy as np
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

# ── Parameters ────────────────────────────────────────────────────────────────
N_INTERSECTIONS = 10
MIN_GAP         = 10
PHASE_COL       = "Driving_Phase"

PHASES      = [0, 1, 2]
PHASE_NAMES = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}

# ── AOI definitions ───────────────────────────────────────────────────────────
AOI_NAMES = {
    1: "Center screen",
    2: "Left screen",
    3: "Right screen",
    4: "DD",
    5: "CID",
    6: "Left mirror",
    7: "Right mirror",
}
AOI_IDS = sorted(AOI_NAMES)

AOI_COLORS = {
    1: "#1f77b4",
    2: "#ff7f0e",
    3: "#2ca02c",
    4: "#d62728",
    5: "#9467bd",
    6: "#8c564b",
    7: "#e377c2",
}

COND_ORDER    = ["Baseline", "Concept B", "Concept A"]
GROUP_EXCLUDE = {"TP5", "TP8"}

# ── Helpers ───────────────────────────────────────────────────────────────────
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


def find_segments(phases, min_gap=MIN_GAP):
    raw, in_seg = [], False
    seg_start = 0
    for i, p in enumerate(phases):
        if p in ("0", "1", "2") and not in_seg:
            in_seg = True; seg_start = i
        elif p == "3" and in_seg:
            raw.append((seg_start, i - 1)); in_seg = False
    if in_seg:
        raw.append((seg_start, len(phases) - 1))
    if not raw:
        return []
    merged = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    while merged and set(phases[merged[0][0]:merged[0][1] + 1]) <= {"0"}:
        merged.pop(0)
    return merged


def trim_segments(segs):
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
            segs = segs[1:]
        else:
            segs = segs[:-1]
    return segs


def load_risky_intersections(path, tp_num):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tp"):
                continue
            parts = line.split(";")
            try:
                if int(parts[0]) != tp_num:
                    continue
                ts = datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
                rows.append((ts, int(parts[1])))
            except (ValueError, IndexError):
                continue
    if not rows:
        return []
    rows.sort(key=lambda r: r[0])
    sessions, current = [], [rows[0]]
    for i in range(1, len(rows)):
        gap = (rows[i][0] - rows[i - 1][0]).total_seconds()
        if gap > 300:
            sessions.append([r[1] for r in current]); current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions


# ── Rotation ──────────────────────────────────────────────────────────────────
def compute_alignment_rotation(tp_dirs):
    left_xs, left_ys   = [], []
    right_xs, right_ys = [], []

    for tp_dir in tp_dirs:
        for fp in sorted(tp_dir.glob("*_simplified.csv")):
            with open(str(fp), encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        qual = float(row["ET_GazeDirectionQuality"])
                        if qual <= 0:
                            continue
                        aoi = int(float(row["ET_IntersectionObjectIndex"]))
                        gx  = float(row["ET_GazeDirectionX"])
                        gy  = float(row["ET_GazeDirectionY"])
                    except (ValueError, KeyError):
                        continue
                    if aoi == 2:
                        left_xs.append(gx); left_ys.append(gy)
                    elif aoi == 3:
                        right_xs.append(gx); right_ys.append(gy)

    if not left_xs or not right_xs:
        print("  WARNING: not enough screen data for rotation; using 0 deg")
        return 0.0

    lx, ly = np.median(left_xs), np.median(left_ys)
    rx, ry = np.median(right_xs), np.median(right_ys)
    angle  = np.degrees(np.arctan2(ry - ly, rx - lx))
    print(f"  Rotation: {-angle:.2f} deg CW (to level left/right screens)")
    return angle


def rotate_gaze(xs, ys, angle_deg):
    alpha = np.radians(-angle_deg)
    xr = xs * np.cos(alpha) - ys * np.sin(alpha)
    yr = xs * np.sin(alpha) + ys * np.cos(alpha)
    return xr, yr


# ── Raw sample collection ─────────────────────────────────────────────────────
def collect_raw_samples_by_phase(filepath, risk_flags):
    """
    Return raw ET samples from risky segments, split by phase.
    {phase_id: {'x': ndarray, 'y': ndarray, 'aoi': ndarray}}
    """
    aoi_list, gx_list, gy_list, ph_list = [], [], [], []

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                qual = float(row["ET_GazeDirectionQuality"])
                if qual <= 0:
                    continue
                aoi_list.append(int(float(row["ET_IntersectionObjectIndex"])))
                gx_list.append(float(row["ET_GazeDirectionX"]))
                gy_list.append(float(row["ET_GazeDirectionY"]))
                ph_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue

    if not aoi_list:
        return {p: {"x": np.array([]), "y": np.array([]), "aoi": np.array([])}
                for p in PHASES}

    aoi_arr = np.array(aoi_list, dtype=int)
    gx_arr  = np.array(gx_list,  dtype=float)
    gy_arr  = np.array(gy_list,  dtype=float)
    ph_arr  = np.array(ph_list)

    # Risky segment mask
    segs = trim_segments(find_segments(ph_arr))
    risky_mask = np.zeros(len(aoi_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            risky_mask[s:e + 1] = True

    result = {}
    for phase_id in PHASES:
        mask = risky_mask & (ph_arr == str(phase_id))
        result[phase_id] = {
            "x":   gx_arr[mask],
            "y":   gy_arr[mask],
            "aoi": aoi_arr[mask],
        }
    return result


def collect_group_raw_samples(tp_dirs):
    """
    Pool raw samples from all TPs.
    Returns: ({cond: {phase_id: {x, y, aoi}}}, n_tps)
    """
    group = {
        cond: {p: {"x": [], "y": [], "aoi": []} for p in PHASES}
        for cond in COND_ORDER
    }
    n_included = 0

    for tp_dir in tp_dirs:
        tp_name = tp_dir.name
        tp_num  = int(tp_name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)

        cond_map = {}
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_map:
                continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            cond_map[cond] = (str(fp), risk_flags)

        if not all(c in cond_map for c in COND_ORDER):
            print(f"  {tp_name}: missing condition(s) — excluded")
            continue

        for cond in COND_ORDER:
            fp, rf = cond_map[cond]
            samples = collect_raw_samples_by_phase(fp, rf)
            for phase_id in PHASES:
                s = samples[phase_id]
                group[cond][phase_id]["x"].extend(s["x"])
                group[cond][phase_id]["y"].extend(s["y"])
                group[cond][phase_id]["aoi"].extend(s["aoi"])

        n_included += 1
        print(f"  {tp_name}: added")

    # Convert to arrays
    for cond in COND_ORDER:
        for phase_id in PHASES:
            d = group[cond][phase_id]
            d["x"]   = np.array(d["x"],   dtype=float)
            d["y"]   = np.array(d["y"],   dtype=float)
            d["aoi"] = np.array(d["aoi"], dtype=int)

    return group, n_included


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_group_gaze_raw(group_samples, n_tps, out_dir, rot_deg=0.0):
    """
    3 rows (Concept A / Concept B / Baseline) x 3 columns (phases).
    Each panel shows every raw ET sample, coloured by AOI.
    """
    rot_label    = f"rotated {-rot_deg:.1f} deg CW" if rot_deg != 0.0 else "raw"
    row_order    = ["Concept A", "Concept B", "Baseline"]
    DOT_SIZE     = 1       # pt²
    DOT_ALPHA    = 0.06    # low alpha — density accumulates
    UC_ALPHA     = 0.03    # even lower for unclassified / road gaze

    fig, axes = plt.subplots(
        3, 3, figsize=(18, 15),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.32, "wspace": 0.08},
    )
    fig.suptitle(
        f"GROUP (N={n_tps})  -  Raw gaze samples by condition and phase  "
        f"(RISKY intersections  |  quality > 0  |  {rot_label})",
        fontsize=12, y=1.015,
    )

    for col_idx, phase_id in enumerate(PHASES):
        axes[0][col_idx].set_title(PHASE_NAMES[phase_id], fontsize=12,
                                   fontweight="bold", pad=8)

    for row_idx, cond_label in enumerate(row_order):
        for col_idx, phase_id in enumerate(PHASES):
            ax  = axes[row_idx][col_idx]
            d   = group_samples[cond_label][phase_id]
            xs  = d["x"]
            ys  = d["y"]
            aoi = d["aoi"]

            ax.set_facecolor("#f5f5f5")
            ax.grid(True, alpha=0.4, color="white", linewidth=0.8)
            ax.tick_params(labelsize=7)

            # Unclassified / road (anything not in AOI_IDS)
            uc_mask = ~np.isin(aoi, AOI_IDS)
            if np.any(uc_mask):
                rx, ry = rotate_gaze(xs[uc_mask], ys[uc_mask], rot_deg)
                ax.scatter(rx, ry, c="#aaaaaa", s=DOT_SIZE, alpha=UC_ALPHA,
                           linewidths=0, rasterized=True, zorder=2)

            # Named AOIs — drawn back-to-front by AOI id
            for aoi_id in AOI_IDS:
                m = (aoi == aoi_id)
                if not np.any(m):
                    continue
                rx, ry = rotate_gaze(xs[m], ys[m], rot_deg)
                ax.scatter(rx, ry, c=AOI_COLORS[aoi_id], s=DOT_SIZE,
                           alpha=DOT_ALPHA, linewidths=0,
                           rasterized=True, zorder=3 + aoi_id)

            n_total = len(xs)
            n_named = int(np.sum(np.isin(aoi, AOI_IDS)))
            ax.text(0.02, 0.98,
                    f"{n_total:,} samples\n{n_named:,} named AOI",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

            if col_idx == 0:
                ax.set_ylabel(cond_label, fontsize=11, fontweight="bold",
                              labelpad=8)
            if row_idx == 2:
                ax.set_xlabel("Gaze X  (<- left | right ->)", fontsize=8)

    # Legend
    patches = [mpatches.Patch(color=AOI_COLORS[a], label=AOI_NAMES[a])
               for a in AOI_IDS]
    patches.append(mpatches.Patch(color="#aaaaaa", label="Unclassified / road"))
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=len(patches),
        fontsize=8, framealpha=0.9,
        bbox_to_anchor=(0.5, -0.04),
        title="AOI colour",
    )

    out_path = os.path.join(out_dir, "GROUP_gaze_raw_risky.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    all_tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")
         and d.name not in GROUP_EXCLUDE],
        key=lambda d: _nat_key(d.name),
    )

    print("Computing alignment rotation...")
    rot_deg = compute_alignment_rotation(all_tp_dirs)

    print("\n=== Collecting raw group samples ===")
    group_samples, n_tps = collect_group_raw_samples(all_tp_dirs)

    print(f"\n=== GROUP raw gaze plot ({n_tps} participants) ===")
    plot_group_gaze_raw(group_samples, n_tps, SIMP_DIR, rot_deg)

    print("\nDone.")


if __name__ == "__main__":
    main()
