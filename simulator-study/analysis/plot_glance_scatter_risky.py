"""
plot_glance_scatter_risky.py

Glance-position scatter plot filtered to RISKY intersection segments only.
Layout: 3 conditions (rows) x 3 phases (columns) = 9 panels.

Flags:
    TP1_ONLY   = True   -> individual per-TP plots: TP1 only (set False for all)
    PLOT_GROUP = True   -> also generate a group-level plot (all TPs pooled)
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

TP1_ONLY   = False  # individual per-TP plots: True = TP1 only, False = all TPs
PLOT_GROUP = True   # generate group-level plot pooling all TPs

# ── Glance detection parameters ───────────────────────────────────────────────
GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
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


# ── Rotation (align left/right screens to same Y level) ──────────────────────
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


# ── Glance detection ──────────────────────────────────────────────────────────
def _run_glance_detection(ts_sel, aoi_sel, gx_sel, gy_sel):
    """Core glance detection on pre-masked arrays."""
    n = len(ts_sel)
    glances = []

    for target in list(AOI_IDS) + [-1]:
        in_aoi = (aoi_sel == target)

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

        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            gap = ts_sel[s] - ts_sel[merged[-1][1]]
            if gap <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        for s, e in merged:
            dur = ts_sel[e] - ts_sel[s]
            if dur < MIN_DUR_MS:
                continue
            submask = in_aoi[s:e + 1]
            n_in = int(np.sum(submask))
            if n_in == 0:
                continue
            glances.append({
                "aoi":         target,
                "mean_x":      float(np.mean(gx_sel[s:e + 1][submask])),
                "mean_y":      float(np.mean(gy_sel[s:e + 1][submask])),
                "duration_ms": float(dur),
                "n_samples":   n_in,
            })

    return glances


def detect_glances_by_phase(filepath, risk_flags):
    """
    Detect glances split by driving phase for risky segments only.
    Returns {phase_id: [glance_dicts]}  for phase_ids 0, 1, 2.
    """
    ts_list, aoi_list, gx_list, gy_list, ph_list = [], [], [], [], []

    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                qual = float(row["ET_GazeDirectionQuality"])
                if qual <= 0:
                    continue
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row["ET_IntersectionObjectIndex"])))
                gx_list.append(float(row["ET_GazeDirectionX"]))
                gy_list.append(float(row["ET_GazeDirectionY"]))
                ph_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {p: [] for p in PHASES}

    ts_arr  = np.array(ts_list,  dtype=float)
    aoi_arr = np.array(aoi_list, dtype=int)
    gx_arr  = np.array(gx_list,  dtype=float)
    gy_arr  = np.array(gy_list,  dtype=float)
    ph_arr  = np.array(ph_list)

    # Base mask: risky intersection segments only
    segs = trim_segments(find_segments(ph_arr))
    risky_mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            risky_mask[s:e + 1] = True

    result = {}
    for phase_id in PHASES:
        mask = risky_mask & (ph_arr == str(phase_id))
        ts_sel  = ts_arr[mask]
        aoi_sel = aoi_arr[mask]
        gx_sel  = gx_arr[mask]
        gy_sel  = gy_arr[mask]

        if len(ts_sel) < 2:
            result[phase_id] = []
            continue

        result[phase_id] = _run_glance_detection(ts_sel, aoi_sel, gx_sel, gy_sel)

    return result


# ── Raw-sample collection (per session) ──────────────────────────────────────
def collect_raw_samples_by_phase(filepath, risk_flags):
    """
    Return raw ET samples from risky segments split by phase.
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


def _render_raw_panel(ax, samples, rot_deg):
    """Render raw ET samples coloured by AOI. Returns sample count."""
    xs  = samples["x"]
    ys  = samples["y"]
    aoi = samples["aoi"]

    ax.set_facecolor("#f0f4ff")
    ax.grid(True, alpha=0.4, color="white", linewidth=0.8)
    ax.tick_params(labelsize=7)

    uc_mask = ~np.isin(aoi, AOI_IDS)
    if np.any(uc_mask):
        rx, ry = rotate_gaze(xs[uc_mask], ys[uc_mask], rot_deg)
        ax.scatter(rx, ry, c="#aaaaaa", s=2, alpha=0.04,
                   linewidths=0, rasterized=True, zorder=2)

    for aoi_id in AOI_IDS:
        m = (aoi == aoi_id)
        if not np.any(m):
            continue
        rx, ry = rotate_gaze(xs[m], ys[m], rot_deg)
        ax.scatter(rx, ry, c=AOI_COLORS[aoi_id], s=2, alpha=0.10,
                   linewidths=0, rasterized=True, zorder=3 + aoi_id)

    return len(xs)


# ── Shared panel renderer ─────────────────────────────────────────────────────
def _render_panel(ax, glances, rot_deg, dot_alpha, dot_size_scale, dot_size_max,
                  show_origin=True, uniform_dot_size=None):
    """Draw one scatter panel; returns (total, named) glance counts.

    If uniform_dot_size is set (pt²), all dots use that fixed size instead of
    scaling by glance duration.
    """
    by_aoi = {a: [] for a in list(AOI_IDS) + [-1]}
    for g in glances:
        by_aoi[g["aoi"]].append(g)

    ax.set_facecolor("#f5f5f5")
    ax.grid(True, alpha=0.4, color="white", linewidth=0.8)
    if show_origin:
        ax.axhline(0, color="#999999", linewidth=0.6, linestyle="--")
        ax.axvline(0, color="#999999", linewidth=0.6, linestyle="--")
    ax.tick_params(labelsize=7)

    def _sizes(gl):
        if uniform_dot_size is not None:
            return [uniform_dot_size] * len(gl)
        return np.clip([g["duration_ms"] * dot_size_scale for g in gl], 4, dot_size_max)

    # Unclassified (grey, behind)
    uc = by_aoi[-1]
    if uc:
        xs = np.array([g["mean_x"] for g in uc])
        ys = np.array([g["mean_y"] for g in uc])
        rx, ry = rotate_gaze(xs, ys, rot_deg)
        ax.scatter(rx, ry, c="#aaaaaa", s=_sizes(uc), alpha=dot_alpha * 0.6,
                   linewidths=0, zorder=2)

    # Named AOIs
    for aoi_id in AOI_IDS:
        gl = by_aoi[aoi_id]
        if not gl:
            continue
        xs = np.array([g["mean_x"] for g in gl])
        ys = np.array([g["mean_y"] for g in gl])
        rx, ry = rotate_gaze(xs, ys, rot_deg)
        ax.scatter(rx, ry, c=AOI_COLORS[aoi_id], s=_sizes(gl), alpha=dot_alpha,
                   edgecolors="none", linewidths=0,
                   zorder=3 + aoi_id)

    total = len(glances)
    named = sum(len(by_aoi[a]) for a in AOI_IDS)
    return total, named


def _add_shared_legend(fig, show_size_legend=True):
    patches = [mpatches.Patch(color=AOI_COLORS[a], label=AOI_NAMES[a])
               for a in AOI_IDS]
    patches.append(mpatches.Patch(color="#aaaaaa", label="Unclassified"))
    if show_size_legend:
        size_handles = [
            plt.scatter([], [], s=np.clip(d * 0.06, 4, 60), c="grey",
                        alpha=0.6, label=f"{d} ms")
            for d in [150, 300, 600, 1000]
        ]
        handles = patches + size_handles
        title   = "AOI colour  |  dot size = glance duration"
    else:
        handles = patches
        title   = "AOI colour"
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        fontsize=7.5, framealpha=0.9,
        bbox_to_anchor=(0.5, -0.04),
        title=title,
    )


# ── Per-TP plot (3 conditions x 3 phases) ────────────────────────────────────
def plot_glance_scatter_phases(tp_name, cond_sessions, out_dir, rot_deg=0.0):
    """
    3 rows (conditions) x 3 columns (phases) grid for a single participant.
    cond_sessions: list of (cond_label, filepath, risk_flags) in COND_ORDER
    """
    rot_label = f"rotated {-rot_deg:.1f} deg CW" if rot_deg != 0.0 else "raw"

    fig, axes = plt.subplots(
        3, 3, figsize=(18, 15),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.32, "wspace": 0.08},
    )
    fig.suptitle(
        f"{tp_name}  -  Glance positions by condition and phase  "
        f"(RISKY intersections  |  gap-fill {GAP_FILL_MS} ms  |  "
        f"min {MIN_DUR_MS} ms  |  {rot_label})",
        fontsize=12, y=1.015,
    )

    for col_idx, phase_id in enumerate(PHASES):
        axes[0][col_idx].set_title(PHASE_NAMES[phase_id], fontsize=12,
                                   fontweight="bold", pad=8)

    for row_idx, (cond_label, filepath, risk_flags) in enumerate(cond_sessions):
        glances_by_phase = detect_glances_by_phase(filepath, risk_flags)

        for col_idx, phase_id in enumerate(PHASES):
            ax = axes[row_idx][col_idx]
            total, named = _render_panel(
                ax, glances_by_phase[phase_id], rot_deg,
                dot_alpha=0.70, dot_size_scale=0.06, dot_size_max=60,
            )
            ax.text(0.02, 0.98, f"{total} glances\n{named} named",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

            if col_idx == 0:
                ax.set_ylabel(cond_label, fontsize=11, fontweight="bold", labelpad=8)
            if row_idx == 2:
                ax.set_xlabel("Gaze X  (<- left | right ->)", fontsize=8)

    _add_shared_legend(fig)

    out_path = os.path.join(out_dir, f"{tp_name}_glance_scatter_risky.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Phase distance & duration stats ──────────────────────────────────────────
def compute_phase_stats(filepath, risk_flags):
    """
    Mean duration (s) and distance (m) per phase across risky segments.
    Returns {phase_id: {'duration_s': float, 'distance_m': float, 'n': int}}
    """
    ts_list, px_list, py_list, ph_list = [], [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                px_list.append(float(row["Position_X"]))
                py_list.append(float(row["Position_Y"]))
                ph_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {p: {"duration_s": np.nan, "distance_m": np.nan, "n": 0}
                for p in PHASES}

    ts_arr = np.array(ts_list, dtype=float)
    px_arr = np.array(px_list, dtype=float)
    py_arr = np.array(py_list, dtype=float)
    ph_arr = np.array(ph_list)

    segs = trim_segments(find_segments(ph_arr))
    durs  = {p: [] for p in PHASES}
    dists = {p: [] for p in PHASES}

    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx >= len(risk_flags) or risk_flags[seg_idx] != 1:
            continue
        for phase_id in PHASES:
            rel = np.where(ph_arr[s:e + 1] == str(phase_id))[0]
            if len(rel) < 2:
                continue
            idx = s + rel
            dur  = (ts_arr[idx[-1]] - ts_arr[idx[0]]) / 1000.0
            dx   = np.diff(px_arr[idx])
            dy   = np.diff(py_arr[idx])
            dist = float(np.sum(np.sqrt(dx ** 2 + dy ** 2)))
            durs[phase_id].append(dur)
            dists[phase_id].append(dist)

    return {
        p: {
            "duration_s": float(np.mean(durs[p]))  if durs[p]  else np.nan,
            "distance_m": float(np.mean(dists[p])) if dists[p] else np.nan,
            "n":          len(durs[p]),
        }
        for p in PHASES
    }


# ── Combined per-TP plot (raw left / glances right, 3×6) ─────────────────────
def plot_tp_combined(tp_name, cond_sessions, out_dir, rot_deg=0.0):
    """
    3 rows x 6 columns per TP:
      cols 0-2  = raw ET samples   (Pre-planning / Planning / Intersection)
      cols 3-5  = detected glances (Pre-planning / Planning / Intersection)
      rows 0-2  = conditions (Baseline / Concept B / Concept A)

    cond_sessions: [(cond_label, filepath, risk_flags), ...] in COND_ORDER
    """
    rot_label = f"rotated {-rot_deg:.1f} deg CW" if rot_deg != 0.0 else "raw"

    fig, axes = plt.subplots(
        3, 6, figsize=(34, 15),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.28, "wspace": 0.08},
    )
    fig.suptitle(
        f"{tp_name}  -  Raw gaze (left) & filtered glances (right) by condition and phase  "
        f"(RISKY intersections  |  gap-fill {GAP_FILL_MS} ms  |  "
        f"min {MIN_DUR_MS} ms  |  {rot_label})",
        fontsize=11, y=1.01,
    )

    # Phase column headers — appear over each block
    for col_idx, phase_id in enumerate(PHASES):
        axes[0][col_idx].set_title(PHASE_NAMES[phase_id], fontsize=11,
                                   fontweight="bold", pad=8)
        axes[0][col_idx + 3].set_title(PHASE_NAMES[phase_id], fontsize=11,
                                       fontweight="bold", pad=8)

    # Reorder so Concept A is on top, Baseline at bottom
    cond_map_local = {c: (fp, rf) for c, fp, rf in cond_sessions}
    row_order = ["Concept A", "Concept B", "Baseline"]
    cond_sessions = [(c, *cond_map_local[c]) for c in row_order if c in cond_map_local]

    for row_idx, (cond_label, filepath, risk_flags) in enumerate(cond_sessions):
        phase_stats    = compute_phase_stats(filepath, risk_flags)
        raw_by_phase   = collect_raw_samples_by_phase(filepath, risk_flags)
        glances_by_phase = detect_glances_by_phase(filepath, risk_flags)

        for col_idx, phase_id in enumerate(PHASES):
            st = phase_stats[phase_id]
            if not np.isnan(st["duration_s"]):
                stat_txt = (f"~{st['distance_m']:.0f} m  ·  ~{st['duration_s']:.1f} s"
                            f"  (n={st['n']})")
            else:
                stat_txt = ""

            # ── Raw gaze panel (cols 0-2) ─────────────────────────────────────
            ax = axes[row_idx][col_idx]
            n = _render_raw_panel(ax, raw_by_phase[phase_id], rot_deg)
            ax.text(0.02, 0.98, f"{n:,} samples",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))
            if stat_txt:
                ax.text(0.98, 0.02, stat_txt,
                        transform=ax.transAxes, fontsize=6.5, va="bottom", ha="right",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))
            if col_idx == 0:
                ax.set_ylabel(cond_label, fontsize=11, fontweight="bold", labelpad=8)
            if row_idx == len(cond_sessions) - 1:
                ax.set_xlabel("Gaze X  (<- left | right ->)", fontsize=8)

            # ── Glance scatter panel (cols 3-5) ───────────────────────────────
            ax = axes[row_idx][col_idx + 3]
            total, named = _render_panel(
                ax, glances_by_phase[phase_id], rot_deg,
                dot_alpha=0.70, dot_size_scale=0.06, dot_size_max=60,
                show_origin=False,
            )
            ax.text(0.02, 0.98, f"{total} glances\n{named} named",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))
            if stat_txt:
                ax.text(0.98, 0.02, stat_txt,
                        transform=ax.transAxes, fontsize=6.5, va="bottom", ha="right",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))
            if row_idx == len(cond_sessions) - 1:
                ax.set_xlabel("Gaze X  (<- left | right ->)", fontsize=8)

    # Derive axis positions for vertical divider and section labels
    fig.canvas.draw()
    x_right_raw = axes[0][2].get_position().x1
    x_left_gln  = axes[0][3].get_position().x0
    x_mid = (x_right_raw + x_left_gln) / 2

    fig.add_artist(plt.Line2D([x_mid, x_mid], [0.04, 0.97],
                              transform=fig.transFigure,
                              color="#666666", linewidth=1.5, linestyle="--", zorder=0))

    y_top = axes[0][0].get_position().y1 + 0.02
    x_raw_mid = (axes[0][0].get_position().x0 + axes[0][2].get_position().x1) / 2
    x_gln_mid = (axes[0][3].get_position().x0 + axes[0][5].get_position().x1) / 2
    fig.text(x_raw_mid, y_top, "Raw gaze samples", fontsize=10, fontweight="bold",
             va="bottom", ha="center", color="#2244aa")
    fig.text(x_gln_mid, y_top, "Filtered glances", fontsize=10, fontweight="bold",
             va="bottom", ha="center", color="#aa4422")

    _add_shared_legend(fig, show_size_legend=True)

    out_path = os.path.join(out_dir, f"{tp_name}_combined_scatter_risky.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Group-level data collection ───────────────────────────────────────────────
def collect_group_glances(tp_dirs):
    """
    Pool glances from all TPs for each (condition, phase) combination.
    Returns: (group_dict, n_tps_included)
        group_dict: {cond: {phase_id: [glances_from_all_tps]}}
    """
    group = {cond: {p: [] for p in PHASES} for cond in COND_ORDER}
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
            print(f"  {tp_name}: missing condition(s) — excluded from group plot")
            continue

        for cond in COND_ORDER:
            fp, rf = cond_map[cond]
            glances_by_phase = detect_glances_by_phase(fp, rf)
            for phase_id in PHASES:
                group[cond][phase_id].extend(glances_by_phase[phase_id])

        n_included += 1
        print(f"  {tp_name}: added to group")

    return group, n_included


# ── Group-level plot ──────────────────────────────────────────────────────────
def plot_group_glance_scatter(group_glances, n_tps, out_dir, rot_deg=0.0,
                              uniform_dots=False, out_filename="GROUP_glance_scatter_risky.png"):
    """
    Group-level 3 x 3 grid: rows = conditions, columns = phases.

    uniform_dots : if True all dots are the same size (no duration encoding).
    out_filename : output PNG basename.
    """
    rot_label = f"rotated {-rot_deg:.1f} deg CW" if rot_deg != 0.0 else "raw"

    fig, axes = plt.subplots(
        3, 3, figsize=(18, 15),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.32, "wspace": 0.08},
    )
    fig.suptitle(
        f"GROUP (N={n_tps})  -  Glance positions by condition and phase  "
        f"(RISKY intersections  |  gap-fill {GAP_FILL_MS} ms  |  "
        f"min {MIN_DUR_MS} ms  |  {rot_label})",
        fontsize=12, y=1.015,
    )

    group_row_order = ["Concept A", "Concept B", "Baseline"]

    for col_idx, phase_id in enumerate(PHASES):
        axes[0][col_idx].set_title(PHASE_NAMES[phase_id], fontsize=12,
                                   fontweight="bold", pad=8)

    for row_idx, cond_label in enumerate(group_row_order):
        for col_idx, phase_id in enumerate(PHASES):
            ax = axes[row_idx][col_idx]
            glances = group_glances[cond_label][phase_id]

            total, named = _render_panel(
                ax, glances, rot_deg,
                dot_alpha=0.30, dot_size_scale=0.04, dot_size_max=40,
                show_origin=False,
                uniform_dot_size=12 if uniform_dots else None,
            )
            ax.text(0.02, 0.98, f"{total} glances\n{named} named",
                    transform=ax.transAxes, fontsize=7, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.8))

            if col_idx == 0:
                ax.set_ylabel(cond_label, fontsize=11, fontweight="bold", labelpad=8)
            if row_idx == 2:
                ax.set_xlabel("Gaze X  (<- left | right ->)", fontsize=8)

    _add_shared_legend(fig, show_size_legend=not uniform_dots)

    out_path = os.path.join(out_dir, out_filename)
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

    print("Computing alignment rotation (all TPs)...")
    rot_deg = compute_alignment_rotation(all_tp_dirs)

    # ── Group plot (always uses all TPs) ─────────────────────────────────────
    if PLOT_GROUP:
        print("\n=== Collecting group data ===")
        group_glances, n_tps = collect_group_glances(all_tp_dirs)
        print(f"\n=== GROUP plot — duration-sized dots ({n_tps} participants) ===")
        plot_group_glance_scatter(group_glances, n_tps, SIMP_DIR, rot_deg,
                                  uniform_dots=False,
                                  out_filename="GROUP_glance_scatter_risky.png")
        print(f"\n=== GROUP plot — uniform dots ({n_tps} participants) ===")
        plot_group_glance_scatter(group_glances, n_tps, SIMP_DIR, rot_deg,
                                  uniform_dots=True,
                                  out_filename="GROUP_glance_scatter_risky_flat.png")

    # ── Per-TP plots ──────────────────────────────────────────────────────────
    tp_dirs = ([d for d in all_tp_dirs if d.name == "TP1"]
               if TP1_ONLY else all_tp_dirs)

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

        cond_sessions = []
        for cond in COND_ORDER:
            if cond not in cond_map:
                print(f"  {tp_name}: missing condition '{cond}', skipping")
                break
            fp, rf = cond_map[cond]
            cond_sessions.append((cond, fp, rf))
        else:
            print(f"\n=== {tp_name} ===")
            tp_out_dir = os.path.join(SIMP_DIR, "combined_scatter_risky")
            plot_tp_combined(tp_name, cond_sessions, tp_out_dir, rot_deg)
            continue

    print("\nDone.")


if __name__ == "__main__":
    main()
