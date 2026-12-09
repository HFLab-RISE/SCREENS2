"""
plot_route_phases.py
Plots the ego vehicle route for all sessions of a given TP on a single figure,
colour-coded by driving phase, with intersection segments labelled 1-10.
Distraction task events (rows where Event_Marker == "Distraction task") are
overlaid as gold stars with sequence numbers.

The label numbering is aligned across all three conditions: leading segments
that contain ONLY phase "0" (no planning or intersection rows) are skipped so
that label "1" always corresponds to the same geographic intersection
regardless of condition.

Usage:
    python plot_route_phases.py
Output:
    TP data/Simplified/<TP>/<TP>_route_by_phase.png
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Config  — change TP / SESSIONS / TITLE here to switch participant
# ---------------------------------------------------------------------------
import re
from pathlib import Path

BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
ROUTE_DIR = os.path.join(BASE, "TP data", "Route plots")   # new output folder

TP = "TP1"

# Auto-discover sessions for the chosen TP
def _detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None

COND_ORDER = ["Baseline", "Concept B", "Concept A"]   # display order (left→right)
RISKY_CSV  = os.path.join(BASE, "designed_risky_intersections.csv")

def discover_sessions(tp):
    """Returns [(tp, fname, cond, session_idx), ...] in COND_ORDER display order.
    session_idx is the 0-based chronological order of the file (001→0, 002→1, …)
    which matches the row groups in designed_risky_intersections.csv."""
    tp_dir = Path(SIMP_DIR) / tp
    found  = {}   # cond → (session_idx, fname)
    for idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
        cond = _detect_condition(fp.name)
        if cond and cond not in found:
            found[cond] = (idx, fp.name)
    return [(tp, found[c][1], c, found[c][0]) for c in COND_ORDER if c in found]


def load_risky_intersections(path, tp_num):
    """
    Returns list of lists indexed by session order (0, 1, 2, …).
    Each inner list is [designed_risk_int, …] for intersections 1-10.
    Sessions are separated by gaps > 5 min between consecutive timestamps.
    """
    from datetime import datetime
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("tp"):
                continue
            parts = line.split(";")
            if int(parts[0]) != tp_num:
                continue
            ts = datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
            rows.append((ts, int(parts[1])))

    if not rows:
        return []

    rows.sort(key=lambda r: r[0])

    sessions, current = [], [rows[0]]
    for i in range(1, len(rows)):
        gap = (rows[i][0] - rows[i-1][0]).total_seconds()
        if gap > 300:          # > 5 min  → new session
            sessions.append([r[1] for r in current])
            current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions


SESSIONS       = discover_sessions(TP)
RISKY_SESSIONS = load_risky_intersections(RISKY_CSV, int(TP.replace("TP", "")))
TITLE          = f"{TP} – Ego Vehicle Route by Driving Phase"

PHASE_COLORS = {
    "0": "#2ca02c",   # Pre-planning
    "1": "#ff7f0e",   # Planning
    "2": "#d62728",   # Intersection
    "3": "#cccccc",   # Between
    "":  "#999999",
}
PHASE_LABELS = {
    "0": "Pre-planning",
    "1": "Planning",
    "2": "Intersection",
    "3": "Between",
}

N_INTERSECTIONS = 10
MIN_GAP         = 10   # rows; gaps <= this between active-phase runs are merged


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_route(filepath):
    """Return arrays of X, Y, Driving_Phase for all rows with valid position data."""
    xs, ys, phases = [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Position_X"] == "":
                continue
            try:
                x = float(row["Position_X"])
                y = float(row["Position_Y"])
                if x == 0.0 and y == 0.0:   # simulator artefact / missing fill
                    continue
                xs.append(x)
                ys.append(y)
                phases.append(row["Driving_Phase"])
            except ValueError:
                pass

    if len(xs) < 10:
        return np.array(xs), np.array(ys), np.array(phases)

    xs     = np.array(xs)
    ys     = np.array(ys)
    phases = np.array(phases)

    # Trim trailing frozen-position block near the spawn/start point.
    # Some sessions end with the simulator teleporting the vehicle back to
    # the spawn area; those rows look like the route starts at the endpoint.
    FROZEN_MIN   = 300   # min consecutive frozen rows to be an artefact
    SPAWN_RADIUS = 200   # frozen position must be within this many m of xs[0]
    last_moving  = len(xs) - 1
    for i in range(len(xs) - 1, 0, -1):
        if abs(xs[i] - xs[i-1]) > 0.5 or abs(ys[i] - ys[i-1]) > 0.5:
            last_moving = i
            break
    frozen_count = len(xs) - 1 - last_moving
    if frozen_count >= FROZEN_MIN:
        dist = np.sqrt((xs[-1] - xs[0])**2 + (ys[-1] - ys[0])**2)
        if dist < SPAWN_RADIUS:
            xs     = xs[:last_moving]   # exclude the jump point itself
            ys     = ys[:last_moving]
            phases = phases[:last_moving]

    return xs, ys, phases


def load_distraction_positions(filepath):
    """
    Return list of (x, y) for rows marked 'Distraction task' in Event_Marker.
    Preserves the order they appear in the file (chronological).
    """
    pts = []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Event_Marker"] != "Distraction task":
                continue
            try:
                pts.append((float(row["Position_X"]), float(row["Position_Y"])))
            except ValueError:
                pass
    return pts


def find_segments(phases, min_gap=MIN_GAP):
    """
    Return merged (start, end) index pairs for runs of phases 0/1/2.
    Gaps of <= min_gap between adjacent runs are merged into one segment.
    Leading segments that contain ONLY phase "0" are dropped so that
    label "1" maps to the same geographic intersection across conditions.
    """
    raw = []
    in_seg = False
    seg_start = 0
    for i, p in enumerate(phases):
        if p in ("0", "1", "2") and not in_seg:
            in_seg = True
            seg_start = i
        elif p == "3" and in_seg:
            raw.append((seg_start, i - 1))
            in_seg = False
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

    # Skip leading phase-0-only opener
    while merged and set(phases[merged[0][0]:merged[0][1] + 1]) <= {"0"}:
        merged.pop(0)

    return merged


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_tp(tp, sessions, title, out_dir, risky_sessions=None):
    if risky_sessions is None:
        risky_sessions = []

    fig, axes = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
    fig.suptitle(title, fontsize=14, y=1.01)

    any_distraction = False

    for ax, (tp_folder, fname, cond_label, session_idx) in zip(axes, sessions):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        xs, ys, phases = load_route(filepath)
        dist_pts = load_distraction_positions(filepath)
        if dist_pts:
            any_distraction = True

        # Faint background route
        ax.plot(xs, ys, color="#dddddd", linewidth=2, zorder=1)

        # Colour-coded phase route
        for i in range(len(xs) - 1):
            color = PHASE_COLORS.get(phases[i], "#999999")
            ax.plot(xs[i:i+2], ys[i:i+2], color=color, linewidth=1.8,
                    solid_capstyle="round", zorder=2)

        # Start / end markers
        ax.scatter(xs[0],  ys[0],  color="black", s=60, zorder=5, marker="o")
        ax.scatter(xs[-1], ys[-1], color="black", s=60, zorder=5, marker="s")

        # Intersection segment labels — coloured by designed risk
        segs = find_segments(phases)
        # Drop the shorter end segment while we have too many (handles both
        # front-artefact and back-artefact sessions)
        while len(segs) > N_INTERSECTIONS:
            if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
                segs = segs[1:]    # first is shorter → artefact at front
            else:
                segs = segs[:-1]   # last is shorter  → artefact at back
        risk_flags = (risky_sessions[session_idx]
                      if session_idx < len(risky_sessions) else [])
        for label_num, (s, e) in enumerate(segs[:N_INTERSECTIONS], start=1):
            mid = (s + e) // 2
            # look up risk: 1=risky (red), 0=non-risky (white), missing=white
            risk = risk_flags[label_num - 1] if label_num - 1 < len(risk_flags) else 0
            if risk:
                bbox_kw = dict(boxstyle="circle,pad=0.15", fc="#ffdddd",
                               ec="#cc0000", linewidth=1.2, alpha=0.9)
                txt_color = "#cc0000"
            else:
                bbox_kw = dict(boxstyle="circle,pad=0.15", fc="white",
                               ec="black", linewidth=0.8, alpha=0.85)
                txt_color = "black"
            ax.text(xs[mid], ys[mid], str(label_num),
                    fontsize=8, fontweight="bold", color=txt_color,
                    ha="center", va="center", zorder=6,
                    bbox=bbox_kw)

        # Distraction task markers
        for seq, (dx, dy) in enumerate(dist_pts, start=1):
            ax.scatter(dx, dy, marker="*", s=220, color="gold",
                       edgecolors="darkorange", linewidths=0.8, zorder=8)
            ax.text(dx + 40, dy + 40, str(seq),
                    fontsize=7, fontweight="bold", color="darkorange",
                    zorder=9)

        # Per-subplot annotation: how many in-window vs total note
        n_in  = len(dist_pts)
        ax.text(0.02, 0.02,
                f"Distraction tasks shown: {n_in}",
                transform=ax.transAxes, fontsize=7, color="darkorange",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

        ax.set_title(cond_label, fontsize=12)
        ax.set_xlabel("X (m)", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("Y (m)", fontsize=9)
        ax.set_aspect("equal")
        ax.set_facecolor("#f5f5f5")
        ax.grid(True, alpha=0.3, color="white")

    # Shared legend — phase colours + risky/non-risky + distraction task symbol
    patches = [mpatches.Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
               for p in ["0", "1", "2", "3"]]

    # Risky / non-risky intersection label proxies
    patches.append(Line2D([0], [0], marker="o", color="w",
                          markerfacecolor="#ffdddd", markeredgecolor="#cc0000",
                          markeredgewidth=1.2, markersize=10,
                          label="Risky intersection"))
    patches.append(Line2D([0], [0], marker="o", color="w",
                          markerfacecolor="white", markeredgecolor="black",
                          markeredgewidth=0.8, markersize=10,
                          label="Non-risky intersection"))

    if any_distraction:
        patches.append(Line2D([0], [0], marker="*", color="w", label="Distraction task",
                              markerfacecolor="gold", markeredgecolor="darkorange",
                              markersize=10))

    fig.legend(handles=patches, loc="lower center",
               ncol=len(patches), fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))

    out_path = os.path.join(out_dir, f"{tp}_route_by_phase.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")





if __name__ == "__main__":
    out_dir = os.path.join(ROUTE_DIR, TP)
    print(f"Sessions found for {TP}: {[s[2] for s in SESSIONS]}")
    print(f"Risky sessions loaded: {len(RISKY_SESSIONS)} session group(s)")
    plot_tp(TP, SESSIONS, TITLE, out_dir, RISKY_SESSIONS)
    print("Done.")
