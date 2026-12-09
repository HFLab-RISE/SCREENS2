"""
plot_glance_scatter_3d_interactive.py
Produces a self-contained interactive HTML file with a 3-D glance scatter
that can be freely rotated, zoomed and hovered in any web browser.

Axes (driver's-eye perspective):
  X  =  GazeDirection X  (← left | right →)
  Y  =  GazeDirection Y  (↓ down | up ↑)
  Z  =  ET_Distance3D    (depth from eyes, metres — near = dash/mirrors, far = screens)

Each dot = one glance (gap-fill ≤ 100 ms, min duration ≥ 150 ms).
Dot size encodes glance duration. Hover shows AOI, duration, depth, sample count.

Outputs (saved in TP data/Simplified/<TP>/):
  <TP>_glance_scatter_3d_interactive.html  — one file per TP, all 3 conditions

Usage:
    python plot_glance_scatter_3d_interactive.py
"""

import csv
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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

# Plotly-compatible colour strings
AOI_COLORS = {
    -1: "rgba(170,170,170,0.4)",
    1:  "#1f77b4",
    2:  "#ff7f0e",
    3:  "#2ca02c",
    4:  "#d62728",
    5:  "#9467bd",
    6:  "#8c564b",
    7:  "#e377c2",
}

GAP_FILL_MS      = 100
MIN_DUR_MS       = 150
MIN_LEFT_SAMPLES = 50

# Camera: driver's eyes looking OUT into the cockpit.
#
# Axis layout:
#   plotly x  =  GazeDirection X  (negative = looking left, positive = right)
#   plotly y  =  GazeDirection Y  (negative = looking down, positive = up)
#   plotly z  =  Distance3D       (small z = near / dash / mirrors, large z = screens)
#
# The driver's eyes sit at z≈0 (origin of the gaze direction vectors).
# Setting eye.z=-2.5 places the camera just "behind" that origin, looking in
# the +z direction (outward toward the screens).
# up=(0,1,0) keeps GazeY as the vertical axis so left/right/up/down feel natural.
# center is offset to roughly where most gaze falls (center-screen area).
CAMERA = dict(
    eye=dict(x=0.0,  y=0.0,   z=-2.5),   # behind the eye origin, looking into scene
    up=dict( x=0,    y=1,     z=0),       # GazeY = up
    center=dict(x=0.05, y=-0.05, z=0.3), # aimed at center-screen region
)

# ---------------------------------------------------------------------------
# Rotation (same anchor-based approach as the static scripts)
# ---------------------------------------------------------------------------
def rotate_gaze(xs, ys, angle_deg):
    alpha = np.radians(-angle_deg)
    return (xs * np.cos(alpha) - ys * np.sin(alpha),
            xs * np.sin(alpha) + ys * np.cos(alpha))


def compute_alignment_rotation():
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

    if not left_xs or not right_xs:
        return 0.0
    angle = np.degrees(np.arctan2(
        np.median(right_ys) - np.median(left_ys),
        np.median(right_xs) - np.median(left_xs),
    ))
    print(f"  Rotation: {-angle:.2f}° CW")
    return angle


# ---------------------------------------------------------------------------
# Glance detection (same as plot_glance_scatter_3d.py)
# ---------------------------------------------------------------------------
def detect_glances_3d(filepath):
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
                d3_arr.append(
                    float(d_str) if d_str and d_str not in ("NaN", "nan", "") else np.nan
                )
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
            if ts_arr[s] - ts_arr[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        for s, e in merged:
            dur = ts_arr[e] - ts_arr[s]
            if dur < MIN_DUR_MS:
                continue
            mask = in_aoi[s:e + 1]
            n_in = int(np.sum(mask))
            if n_in == 0:
                continue
            d3_vals = d3_arr[s:e + 1][mask]
            glances.append({
                "aoi":         target,
                "mean_x":      float(np.mean(gx_arr[s:e + 1][mask])),
                "mean_y":      float(np.mean(gy_arr[s:e + 1][mask])),
                "mean_dist3d": float(np.nanmean(d3_vals)),
                "duration_ms": float(dur),
                "n_samples":   n_in,
            })

    return glances


# ---------------------------------------------------------------------------
# Build interactive figure for one TP
# ---------------------------------------------------------------------------
def build_tp_figure(tp, sessions, rot_deg=0.0):
    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "scatter3d"}] * 3],
        subplot_titles=[cond for _, _, cond in sessions],
        horizontal_spacing=0.02,
    )

    # Track which AOIs actually appear (for legend deduplication)
    legend_shown = set()

    for col_i, (tp_folder, fname, cond_label) in enumerate(sessions, start=1):
        filepath = os.path.join(SIMP_DIR, tp_folder, fname)
        glances  = detect_glances_3d(filepath)

        by_aoi = {}
        for g in glances:
            by_aoi.setdefault(g["aoi"], []).append(g)

        scene_id = f"scene{col_i}" if col_i > 1 else "scene"

        for aoi_id in [-1] + AOI_IDS:
            gl = by_aoi.get(aoi_id, [])
            if not gl:
                continue

            xs   = np.array([g["mean_x"]      for g in gl])
            ys   = np.array([g["mean_y"]       for g in gl])
            zs   = np.array([g["mean_dist3d"]  for g in gl])
            durs = np.array([g["duration_ms"]  for g in gl])
            ns   = np.array([g["n_samples"]    for g in gl])

            valid = ~np.isnan(zs)
            xs, ys, zs, durs, ns = xs[valid], ys[valid], zs[valid], durs[valid], ns[valid]
            if not len(xs):
                continue

            rx, ry = rotate_gaze(xs, ys, rot_deg)

            # Marker size: 4–18 px range (plotly uses different units)
            sz = np.clip(durs / 60, 4, 18)

            hover = [
                f"<b>{AOI_NAMES[aoi_id]}</b><br>"
                f"Duration: {d:.0f} ms<br>"
                f"Distance: {z:.2f} m<br>"
                f"Samples: {int(ni)}<br>"
                f"Gaze X: {x:.3f}<br>"
                f"Gaze Y: {y:.3f}"
                for x, y, z, d, ni in zip(rx, ry, zs, durs, ns)
            ]

            show_in_legend = aoi_id not in legend_shown
            legend_shown.add(aoi_id)

            fig.add_trace(
                go.Scatter3d(
                    x=rx, y=ry, z=zs,
                    mode="markers",
                    name=AOI_NAMES[aoi_id],
                    legendgroup=str(aoi_id),
                    showlegend=show_in_legend,
                    marker=dict(
                        size=sz,
                        color=AOI_COLORS[aoi_id],
                        opacity=0.35 if aoi_id == -1 else 0.7,
                        line=dict(width=0),
                    ),
                    text=hover,
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=1, col=col_i,
            )

        # Per-panel axis settings
        axis_cfg = dict(
            scene=dict(
                # x-axis range is reversed to compensate for the mirror effect
                # that occurs when the camera looks in the +z direction:
                # without reversal, positive GazeX (right gaze) appears on the
                # visual left; the reversed range corrects this so the layout
                # matches what the driver actually sees.
                xaxis=dict(title="Gaze X  (← left | right →)",
                           range=[0.95, -0.85], showgrid=True),
                yaxis=dict(title="Gaze Y  (↓ down | up ↑)",
                           showgrid=True),
                zaxis=dict(title="Distance (m)",
                           range=[0.5, 2.8], showgrid=True),
                camera=CAMERA,
                aspectmode="manual",
                aspectratio=dict(x=1.3, y=0.5, z=1.5),  # wide × shallow × deep
            )
        )
        fig.update_layout(**{scene_id: axis_cfg["scene"]})

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{tp}  –  Glance positions (driver's-eye view)</b><br>"
                f"<sup>X = Gaze left/right · Y = Gaze up/down · Z = vergence distance  |  "
                f"gap-fill {GAP_FILL_MS} ms · min {MIN_DUR_MS} ms · "
                f"rotated {-rot_deg:.1f}°CW<br>"
                f"Rotate: left-drag · Zoom: scroll · Pan: right-drag</sup>"
            ),
            x=0.5, xanchor="center",
        ),
        legend=dict(
            title="AOI",
            itemsizing="constant",
            tracegroupgap=4,
        ),
        margin=dict(l=0, r=0, t=90, b=0),
        height=700,
    )

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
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
        fig = build_tp_figure(tp, sessions, rot_deg=rot_deg)

        out_path = os.path.join(out_dir, f"{tp}_glance_scatter_3d_interactive.html")
        fig.write_html(out_path, include_plotlyjs="cdn")
        print(f"Saved: {out_path}")

    print("\nDone. Open the .html files in any browser to interact.")
