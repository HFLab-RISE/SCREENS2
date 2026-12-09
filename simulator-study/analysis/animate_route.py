"""
animate_route.py
Produces an MP4 animation of the ego vehicle driving along the simulator route.
Colour-codes the trail by driving phase and shows a directional truck marker.

Usage:
    python animate_route.py
Outputs one MP4 per session to TP data/Simplified/<TP>/.
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrow

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")

SESSIONS = [
    ("TP1", "001_TP1_ConceptB_260414_simplified.csv",  "TP1 – Concept B"),
    ("TP1", "002_TP1_Baseline_260414_simplified.csv",   "TP1 – Baseline"),
    ("TP1", "003_TP1_ConceptA_260414_simplified.csv",   "TP1 – Concept A"),
]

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
    "":  "",
}

FPS        = 30
SPEED      = 8       # playback speed multiplier (8x = ~1 min animation for a ~8 min drive)
TRAIL_LEN  = 80      # number of frames to keep in the fading trail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_route(filepath):
    xs, ys, phases = [], [], []
    prev_pos = None
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Position_X"] == "":
                continue
            pos = (row["Position_X"], row["Position_Y"])
            if pos == prev_pos:
                continue
            try:
                xs.append(float(row["Position_X"]))
                ys.append(float(row["Position_Y"]))
                phases.append(row["Driving_Phase"])
                prev_pos = pos
            except ValueError:
                pass
    return np.array(xs), np.array(ys), np.array(phases)


def make_animation(tp, fname, title):
    filepath = os.path.join(SIMP_DIR, tp, fname)
    xs, ys, phases = load_route(filepath)

    # Subsample to target playback speed
    step = max(1, SPEED)
    xs_s = xs[::step]
    ys_s = ys[::step]
    ph_s = phases[::step]
    n_frames = len(xs_s)

    # Axis limits with padding
    pad = 200
    xlim = (xs.min() - pad, xs.max() + pad)
    ylim = (ys.min() - pad, ys.max() + pad)

    fig, ax = plt.subplots(figsize=(8, 9))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, alpha=0.3, color="white")
    ax.set_xlabel("X (m)", fontsize=10)
    ax.set_ylabel("Y (m)", fontsize=10)

    # Static full route (faint background)
    ax.plot(xs, ys, color="#dddddd", linewidth=2, zorder=1)

    # Start/end markers
    ax.scatter(xs[0],  ys[0],  color="black", s=60, zorder=5, marker="o")
    ax.scatter(xs[-1], ys[-1], color="black", s=60, zorder=5, marker="s")

    # Dynamic elements
    trail_lines = []
    truck_marker, = ax.plot([], [], "o", color="black",
                            markersize=10, zorder=10,
                            markeredgecolor="white", markeredgewidth=1.5)
    direction_arrow = [None]

    phase_text = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                         fontsize=11, fontweight="bold", va="top",
                         bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    progress_text = ax.text(0.98, 0.97, "", transform=ax.transAxes,
                            fontsize=9, va="top", ha="right", color="#555555")

    # Legend
    patches = [mpatches.Patch(color=PHASE_COLORS[p], label=f"{PHASE_LABELS[p]}")
               for p in ["0", "1", "2", "3"]]
    ax.legend(handles=patches, loc="lower right", fontsize=8, framealpha=0.9)

    ax.set_title(title, fontsize=13, pad=10)

    def init():
        truck_marker.set_data([], [])
        phase_text.set_text("")
        progress_text.set_text("")
        return []

    def update(frame):
        # Remove old trail lines beyond trail length
        while len(trail_lines) > TRAIL_LEN:
            trail_lines.pop(0).remove()

        # Remove old direction arrow
        if direction_arrow[0] is not None:
            direction_arrow[0].remove()
            direction_arrow[0] = None

        if frame > 0:
            color = PHASE_COLORS.get(ph_s[frame - 1], "#999999")
            line, = ax.plot(xs_s[frame-1:frame+1], ys_s[frame-1:frame+1],
                            color=color, linewidth=2.5, solid_capstyle="round", zorder=3)
            trail_lines.append(line)

        # Truck position
        x, y = xs_s[frame], ys_s[frame]
        truck_marker.set_data([x], [y])

        # Direction arrow
        if frame + 1 < n_frames:
            dx = xs_s[frame+1] - x
            dy = ys_s[frame+1] - y
            norm = np.hypot(dx, dy)
            if norm > 0:
                scale = 90
                arr = ax.annotate("", xy=(x + dx/norm*scale, y + dy/norm*scale),
                                  xytext=(x, y),
                                  arrowprops=dict(arrowstyle="-|>", color="black",
                                                  lw=1.5, mutation_scale=14),
                                  zorder=11)
                direction_arrow[0] = arr

        # Phase label
        ph = ph_s[frame]
        label = PHASE_LABELS.get(ph, "")
        color = PHASE_COLORS.get(ph, "#999999")
        phase_text.set_text(f"Phase: {label}")
        phase_text.get_bbox_patch().set_facecolor(color)
        phase_text.get_bbox_patch().set_alpha(0.25)

        # Progress
        pct = frame / (n_frames - 1) * 100
        progress_text.set_text(f"{pct:.0f}%")

        return trail_lines + [truck_marker, phase_text, progress_text]

    anim = FuncAnimation(fig, update, frames=n_frames,
                         init_func=init, blit=False, interval=1000/FPS)

    out_path = os.path.join(SIMP_DIR, tp,
                            os.path.splitext(fname)[0] + "_animation.gif")
    writer = PillowWriter(fps=FPS)
    print(f"  Rendering {n_frames} frames -> {os.path.basename(out_path)} ...")
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for tp, fname, title in SESSIONS:
        print(f"\n{title}")
        make_animation(tp, fname, title)
    print("\nAll done.")
