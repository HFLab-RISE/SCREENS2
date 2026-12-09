"""
plot_route_all_tp.py
Plots ego-vehicle routes for ALL TPs in a single wide figure.

Layout  : 4 TP-rows × 4 TPs-per-row  →  4 subplot-rows × 12 subplot-columns.
          Each TP block = 3 side-by-side panels (Baseline | Concept B | Concept A).
          Route coloured by driving phase; numbered labels red=risky, white=non-risky.

Output:
    TP data/Route plots/ALL_TPs_routes.png
"""

import csv
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
ROUTE_DIR = os.path.join(BASE, "TP data", "Route plots")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

PHASE_COLORS = {
    "0": "#2ca02c",
    "1": "#ff7f0e",
    "2": "#d62728",
    "3": "#cccccc",
    "":  "#999999",
}
PHASE_LABELS = {
    "0": "Pre-planning",
    "1": "Planning",
    "2": "Intersection",
    "3": "Between",
}

N_INTERSECTIONS = 10
MIN_GAP         = 10
NCOLS_TP        = 1   # TPs per row (1 → portrait layout, one TP per row)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def load_route(filepath):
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
    FROZEN_MIN   = 300
    SPAWN_RADIUS = 200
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
    raw, in_seg = [], False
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
    while merged and set(phases[merged[0][0]:merged[0][1] + 1]) <= {"0"}:
        merged.pop(0)
    return merged


def trim_segments(segs):
    """Drop the shorter end segment while len > N_INTERSECTIONS.
    This handles both front-artefact and back-artefact sessions."""
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
            segs = segs[1:]    # first is shorter → artefact at front
        else:
            segs = segs[:-1]   # last is shorter  → artefact at back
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
            sessions.append([r[1] for r in current])
            current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions


def discover_all_tps():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )
    result = []
    for tp_dir in tp_dirs:
        found = {}
        for idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = _detect_condition(fp.name)
            if cond and cond not in found:
                found[cond] = (idx, fp.name)
        if found:
            result.append((tp_dir.name, found))
    return result


# ---------------------------------------------------------------------------
# Draw one phase-coloured cell
# ---------------------------------------------------------------------------
def draw_cell(ax, filepath, risk_flags):
    xs, ys, phases = load_route(filepath)
    if len(xs) == 0:
        return False

    dist_pts = load_distraction_positions(filepath)

    ax.plot(xs, ys, color="#dddddd", linewidth=2, zorder=1)
    for i in range(len(xs) - 1):
        color = PHASE_COLORS.get(phases[i], "#999999")
        ax.plot(xs[i:i + 2], ys[i:i + 2],
                color=color, linewidth=1.8,
                solid_capstyle="round", zorder=2)

    ax.scatter(xs[0],  ys[0],  color="black", s=40, zorder=5, marker="o")
    ax.scatter(xs[-1], ys[-1], color="black", s=40, zorder=5, marker="s")

    segs = trim_segments(find_segments(phases))
    for label_num, (s, e) in enumerate(segs, start=1):
        mid  = (s + e) // 2
        risk = risk_flags[label_num - 1] if label_num - 1 < len(risk_flags) else 0
        if risk:
            bbox_kw   = dict(boxstyle="circle,pad=0.12", fc="#ffdddd",
                             ec="#cc0000", linewidth=1.1, alpha=0.9)
            txt_color = "#cc0000"
        else:
            bbox_kw   = dict(boxstyle="circle,pad=0.12", fc="white",
                             ec="black", linewidth=0.7, alpha=0.85)
            txt_color = "black"
        ax.text(xs[mid], ys[mid], str(label_num),
                fontsize=7, fontweight="bold", color=txt_color,
                ha="center", va="center", zorder=6, bbox=bbox_kw)

    for seq, (dx, dy) in enumerate(dist_pts, start=1):
        ax.scatter(dx, dy, marker="*", s=180, color="gold",
                   edgecolors="darkorange", linewidths=0.8, zorder=8)
        ax.text(dx + 40, dy + 40, str(seq),
                fontsize=6, fontweight="bold", color="darkorange", zorder=9)

    return True


# ---------------------------------------------------------------------------
# Plot one group of TPs (called twice for first/second half)
# ---------------------------------------------------------------------------
def plot_group(tp_list, out_path, fig_title):
    n_tp   = len(tp_list)
    n_cond = len(COND_ORDER)
    nrows  = (n_tp + NCOLS_TP - 1) // NCOLS_TP
    ncols  = NCOLS_TP * n_cond

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 5.5, nrows * 5.5),
        squeeze=False,
    )

    no_data_axes = []
    data_axes    = []

    for tp_idx, (tp_name, found) in enumerate(tp_list):
        tp_row = tp_idx // NCOLS_TP
        tp_col = tp_idx % NCOLS_TP
        tp_num = int(tp_name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)

        for cond_idx, cond in enumerate(COND_ORDER):
            subplot_col = tp_col * n_cond + cond_idx
            ax = axes[tp_row][subplot_col]

            ax.set_title(cond, fontsize=7.5, color=COND_COLORS[cond],
                         fontweight="bold", pad=3)

            if cond_idx == 0:
                ax.set_ylabel(tp_name, fontsize=9, fontweight="bold",
                              rotation=90, labelpad=4)

            if cond not in found:
                ax.text(0.5, 0.5, "No data",
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=9, color="#aaaaaa", fontstyle="italic")
                ax.set_facecolor("#f0f0f0")
                no_data_axes.append(ax)
                continue

            session_idx, fname = found[cond]
            filepath   = os.path.join(SIMP_DIR, tp_name, fname)
            risk_flags = (risky_sessions[session_idx]
                          if session_idx < len(risky_sessions) else [])

            ok = draw_cell(ax, filepath, risk_flags)
            if not ok:
                ax.text(0.5, 0.5, "Empty file",
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=9, color="#aaaaaa", fontstyle="italic")
                no_data_axes.append(ax)
            else:
                data_axes.append(ax)

            ax.set_aspect("equal")
            ax.set_facecolor("#f5f5f5")
            ax.grid(True, alpha=0.3, color="white")
            ax.tick_params(labelsize=5.5)

        print(f"  {tp_name} done")

    # Match no-data panel size to data panels
    if data_axes and no_data_axes:
        xlims = [ax.get_xlim() for ax in data_axes]
        ylims = [ax.get_ylim() for ax in data_axes]
        gxlim = (min(x[0] for x in xlims), max(x[1] for x in xlims))
        gylim = (min(y[0] for y in ylims), max(y[1] for y in ylims))
        for ax in no_data_axes:
            ax.set_xlim(gxlim)
            ax.set_ylim(gylim)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=5.5)

    # Hide unused panels
    for tp_idx in range(n_tp, nrows * NCOLS_TP):
        tp_row = tp_idx // NCOLS_TP
        tp_col = tp_idx % NCOLS_TP
        for cond_idx in range(n_cond):
            axes[tp_row][tp_col * n_cond + cond_idx].set_visible(False)

    # Shared legend
    phase_patches = [mpatches.Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
                     for p in ["0", "1", "2", "3"]]
    risk_handles  = [
        Line2D([0], [0], marker="o", color="w", markersize=9,
               markerfacecolor="#ffdddd", markeredgecolor="#cc0000",
               markeredgewidth=1.1, label="Risky intersection"),
        Line2D([0], [0], marker="o", color="w", markersize=9,
               markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=0.7, label="Non-risky intersection"),
        Line2D([0], [0], marker="*", color="w", markersize=10,
               markerfacecolor="gold", markeredgecolor="darkorange",
               label="Distraction task"),
    ]
    fig.legend(handles=phase_patches + risk_handles,
               loc="lower center", ncol=len(phase_patches) + len(risk_handles),
               fontsize=9, framealpha=0.95,
               bbox_to_anchor=(0.5, -0.01),
               title="Driving phase  /  Intersection type",
               title_fontsize=9)

    fig.suptitle(fig_title, fontsize=12, y=1.002)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    all_tps = discover_all_tps()
    n_tp    = len(all_tps)

    # Fixed groups of 4 TPs per figure (one TP per row, 4 rows per figure)
    group_size = 4
    groups = [all_tps[i:i + group_size]
              for i in range(0, n_tp, group_size)]

    print(f"Found {n_tp} TPs — plotting {len(groups)} figures of "
          f"{group_size} TPs each")

    for fig_idx, group in enumerate(groups, start=1):
        names = [t[0] for t in group]
        out_path = os.path.join(ROUTE_DIR,
                                f"ALL_TPs_routes_part{fig_idx}.png")
        title = (f"Ego Vehicle Routes — {names[0]} to {names[-1]}  "
                 f"(Figure {fig_idx}/{len(groups)})  "
                 "|  Baseline · Concept B · Concept A")
        print(f"\n--- Figure {fig_idx}: {names} ---")
        plot_group(group, out_path, title)

    print("Done.")


if __name__ == "__main__":
    main()
