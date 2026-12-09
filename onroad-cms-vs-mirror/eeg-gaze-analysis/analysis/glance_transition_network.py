"""
glance_transition_network.py

Directed glance-transition network, group level (all 10 TPs pooled).
2x2 layout: CMS D1 | CMS D2 / Mirror D1 | Mirror D2.
Nodes placed at approximate cab spatial positions (mirrors left/right,
instruments centre, road ahead top-centre).
Directed edges; thickness = transition count (log-scaled).
One figure per section (reversing, driving).

Requires: networkx  (pip install networkx)
Data source: merged/ CSVs (with ET_GazeHeading/Pitch added by add_gaze_direction.py)
"""

import os, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import networkx as nx
except ImportError:
    raise ImportError("networkx is required.  Install with:  pip install networkx")

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
OUT_DIR    = os.path.join(BASE_DIR, "All TPs (100ms)", "Reversing")
os.makedirs(OUT_DIR, exist_ok=True)

SECTION = "both"   # "reversing" | "driving" | "both"

# ── Parameters ─────────────────────────────────────────────────────────────────
GAP_FILL_MS   = 75
MIN_DUR_MS    = 100
MIN_QUALITY   = 0
# Minimum edge frequency: fraction of that panel's total transitions
MIN_EDGE_FRAC = 0.005   # 0.5 % threshold — adjust if plot is too cluttered / sparse
MIN_EDGE_W    = 0.6
MAX_EDGE_W    = 11.0
EDGE_ALPHA    = 0.72
ARROW_RAD     = 0.22    # arc curvature (applied to all edges; ±sign separates bidirectional pairs)

# ── Shared lookup tables ───────────────────────────────────────────────────────
COND_SPECS = [
    ("CMS",    "1", "CMS D1"),
    ("CMS",    "2", "CMS D2"),
    ("Mirror", "1", "Mirror D1"),
    ("Mirror", "2", "Mirror D2"),
]
TP_LABELS = [f"TP{i}" for i in range(1, 11)]

SECTION_MARKERS = {
    "reversing": ("START_REVERSE", "END_REVERSE"),
    "driving":   ("START_DRIVE",   "END_DRIVE"),
}

AOI_STR_TO_INT = {
    "No AoI":             -1,
    "Left (class 2)":      1,
    "Left (class 4)":      2,
    "Instrument cluster":  3,
    "SID":                 4,
    "Buttons":             5,
    "Right (class 2)":     6,
    "Right (class 4)":     7,
    "Class 5":             8,
    "Class 6":             9,
}

AOI_LABEL = {
    -1: "No AoI",
     1: "L cls2",  2: "L cls4",
     3: "Cluster", 4: "SID",  5: "Buttons",
     6: "R cls2",  7: "R cls4",
     8: "Cls5",    9: "Cls6",
}

# Spatial positions: x = left(-) / right(+),  y = down(-) / up(+)
# Mirrors on the outer flanks, instruments centre, road ahead at top
NODE_POS = {
    -1: ( 0.0,  2.5),   # Road ahead / No AoI
     1: (-4.5,  0.5),   # Left cls2  (wide-angle, outermost)
     2: (-3.0,  0.5),   # Left cls4  (main mirror)
     3: (-0.7, -0.2),   # Instrument cluster
     4: ( 0.7, -0.2),   # SID
     5: ( 0.0, -1.0),   # Buttons
     6: ( 4.5,  0.5),   # Right cls2
     7: ( 3.0,  0.5),   # Right cls4
     8: (-3.8, -1.2),   # Class 5 (e.g. trottoir / curb mirror, left)
     9: ( 3.8, -1.2),   # Class 6 (trottoir / curb mirror, right)
}

MIRROR_AOIS = {1, 2, 6, 7}
MIRROR_COLORS_BY_COND = {
    "CMS":    {1: "#E91E63", 6: "#E91E63", 2: "#F48FB1", 7: "#F48FB1"},
    "Mirror": {1: "#E65100", 6: "#E65100", 2: "#FFAB40", 7: "#FFAB40"},
}

def get_node_color(aoi_id, cond):
    if aoi_id == -1:
        return "#cccccc"
    if aoi_id in MIRROR_AOIS and cond in MIRROR_COLORS_BY_COND:
        return MIRROR_COLORS_BY_COND[cond][aoi_id]
    return "#aaaaaa"


# ── File / data helpers ────────────────────────────────────────────────────────
def find_merged_file(tp, cond, drv):
    p = os.path.join(MERGED_DIR, f"{tp}_{cond}_drive{drv}.csv")
    return p if os.path.exists(p) else None


def load_section_raw(fpath, section):
    start_mk, end_mk = SECTION_MARKERS[section]
    cols = ["Timestamp", "EventMarker", "ET_GazeHeading", "ET_GazePitch",
            "ET_GazeDirectionQuality", "ET_IntersectionObjectIndex"]
    try:
        df = pd.read_csv(fpath, low_memory=False, usecols=cols)
    except Exception:
        return None
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    em   = df["EventMarker"].astype(str)
    srow = df[em.str.contains(start_mk, na=False)]
    erow = df[em.str.contains(end_mk,   na=False)]
    if len(srow) == 0 or len(erow) == 0:
        return None
    t0, t1 = srow["Timestamp"].iloc[0], erow["Timestamp"].iloc[0]
    sec = df[(df["Timestamp"] >= t0) & (df["Timestamp"] <= t1)].copy()
    sec["quality"] = pd.to_numeric(sec["ET_GazeDirectionQuality"], errors="coerce").fillna(0)
    sec = sec[sec["quality"] > MIN_QUALITY].reset_index(drop=True)
    sec["heading_deg"] = np.degrees(pd.to_numeric(sec["ET_GazeHeading"], errors="coerce"))
    sec["pitch_deg"]   = np.degrees(pd.to_numeric(sec["ET_GazePitch"],   errors="coerce"))
    sec["aoi"] = sec["ET_IntersectionObjectIndex"].map(AOI_STR_TO_INT).fillna(-1).astype(int)
    return sec[["Timestamp", "heading_deg", "pitch_deg", "aoi"]].dropna(
        subset=["heading_deg", "pitch_deg"])


def detect_glances(df):
    """
    Detect glances per AOI with gap-fill and min-duration filter.
    Returns list of {aoi, onset} dicts (onset = Timestamp of first frame).
    """
    if len(df) < 2:
        return []
    ts  = df["Timestamp"].values.astype(float)
    aoi = df["aoi"].values
    n   = len(ts)
    glances = []
    for target in np.unique(aoi):
        mask = (aoi == target)
        raw_runs = []
        i = 0
        while i < n:
            if mask[i]:
                j = i + 1
                while j < n and mask[j]:
                    j += 1
                raw_runs.append([i, j - 1])
                i = j
            else:
                i += 1
        if not raw_runs:
            continue
        merged = [raw_runs[0]]
        for s, e in raw_runs[1:]:
            if ts[s] - ts[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for s, e in merged:
            if ts[e] - ts[s] >= MIN_DUR_MS:
                glances.append({"aoi": int(target), "onset": float(ts[s])})
    return glances


# ── Transition collection ──────────────────────────────────────────────────────
def collect_transitions(section):
    """
    Returns:
        trans  : {(cond, drv): defaultdict  (src_aoi, dst_aoi) -> count}
        n_tps  : number of TPs that contributed data
    """
    trans = {(c, d): defaultdict(int) for c, d, _ in COND_SPECS}
    n_tps = 0
    for tp in TP_LABELS:
        ok = False
        for cond, drv, _ in COND_SPECS:
            fpath = find_merged_file(tp, cond, drv)
            if fpath is None:
                continue
            df_sec = load_section_raw(fpath, section)
            if df_sec is None or len(df_sec) == 0:
                continue
            gl = sorted(detect_glances(df_sec), key=lambda g: g["onset"])
            for i in range(len(gl) - 1):
                trans[(cond, drv)][(gl[i]["aoi"], gl[i + 1]["aoi"])] += 1
            ok = True
        if ok:
            n_tps += 1
            print(f"  {tp}: added")
    return trans, n_tps


# ── Panel renderer ─────────────────────────────────────────────────────────────
def draw_network_panel(ax, trans_dict, title, cond, global_max):
    """
    Draw one transition-network panel using networkx + matplotlib.
    global_max: the largest single transition count across all panels in this
                figure — used for consistent edge-width scaling.
    """
    total     = sum(trans_dict.values())
    min_count = max(1, int(np.ceil(total * MIN_EDGE_FRAC)))

    # Filter: no self-loops, above frequency threshold
    edges = [(s, d, c) for (s, d), c in trans_dict.items()
             if s != d and c >= min_count]

    ax.set_facecolor("#f5f5f5")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)

    if not edges:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#999")
        ax.axis("off")
        return

    active   = sorted({n for s, d, _ in edges for n in (s, d)})
    pos      = {n: NODE_POS[n] for n in active}
    ncolors  = [get_node_color(n, cond) for n in active]

    # Node size proportional to total in+out transition flow
    flow = defaultdict(int)
    for s, d, c in edges:
        flow[s] += c
        flow[d] += c
    max_flow = max(flow.values()) if flow else 1
    nsizes   = [300 + 1800 * flow.get(n, 0) / max_flow for n in active]

    # Build directed graph
    G = nx.DiGraph()
    G.add_nodes_from(active)
    for s, d, c in edges:
        G.add_edge(s, d, weight=c)

    edge_list = list(G.edges())
    widths    = [np.interp(np.log1p(G[s][d]["weight"]),
                           [0, np.log1p(global_max)],
                           [MIN_EDGE_W, MAX_EDGE_W])
                 for s, d in edge_list]

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, nodelist=active,
                           node_color=ncolors, node_size=nsizes,
                           alpha=0.93, linewidths=1.2, edgecolors="white",
                           ax=ax)
    # Labels — white on coloured nodes, dark on grey
    font_colors = {n: ("white" if get_node_color(n, cond) not in ("#cccccc", "#aaaaaa")
                        else "#333333")
                   for n in active}
    for n in active:
        x, y = NODE_POS[n]
        ax.text(x, y, AOI_LABEL[n], ha="center", va="center",
                fontsize=6.0, fontweight="bold",
                color=font_colors[n], zorder=5)

    # Edges: use +rad if src < dst, -rad for reverse, so bidirectional pairs separate
    edge_set = set(edge_list)
    for (s, d), w in zip(edge_list, widths):
        has_rev = (d, s) in edge_set
        rad     = (ARROW_RAD if s < d else -ARROW_RAD) if has_rev else 0.12
        try:
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(s, d)],
                width=w,
                edge_color="#333333",
                alpha=EDGE_ALPHA,
                connectionstyle=f"arc3,rad={rad}",
                arrows=False,
                ax=ax,
            )
        except TypeError:
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(s, d)],
                width=w,
                edge_color="#333333",
                alpha=EDGE_ALPHA,
                connectionstyle=f"arc3,rad={rad}",
                arrows=False,
                ax=ax,
            )

    ax.text(0.02, 0.98,
            f"{total} transitions\n{len(edges)} edges shown (>= {min_count})",
            transform=ax.transAxes, fontsize=6.5, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))
    ax.axis("off")


# ── Main ───────────────────────────────────────────────────────────────────────
def plot_transition_network(section):
    print(f"\n=== Glance Transition Network -- {section.capitalize()} ===")
    trans, n_tps = collect_transitions(section)

    # Global max (within this section) for consistent width scaling
    global_max = max(
        (c for t in trans.values() for (s, d), c in t.items() if s != d),
        default=1,
    )
    print(f"  Global max single-transition count: {global_max}")

    fig, axes = plt.subplots(2, 2, figsize=(18, 13),
                              gridspec_kw={"hspace": 0.10, "wspace": 0.04})
    fig.suptitle(
        f"GROUP (N={n_tps})  --  Glance transition network  |  {section} section\n"
        f"directed edges  |  thickness = transition count (log-scaled)  |  "
        f"min {MIN_EDGE_FRAC*100:.1f}% of panel total shown",
        fontsize=11, y=1.01,
    )

    # Fixed axis limits from NODE_POS (same in all panels -> spatial consistency)
    all_x = [p[0] for p in NODE_POS.values()]
    all_y = [p[1] for p in NODE_POS.values()]
    xlim  = (min(all_x) - 1.3, max(all_x) + 1.3)
    ylim  = (min(all_y) - 0.9, max(all_y) + 0.9)

    for idx, (cond, drv, label) in enumerate(COND_SPECS):
        row, col = divmod(idx, 2)
        ax = axes[row][col]
        t  = dict(trans[(cond, drv)])
        n_shown = len([(s, d) for (s, d), c in t.items()
                        if s != d and c >= max(1, int(np.ceil(sum(t.values()) * MIN_EDGE_FRAC)))])
        print(f"  {label}: {sum(t.values())} total transitions  |  {n_shown} edges shown")
        draw_network_panel(ax, t, label, cond, global_max)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    out_path = os.path.join(OUT_DIR, f"GROUP_glance_transitions_{section}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    sections = ["reversing", "driving"] if SECTION == "both" else [SECTION]
    for sec in sections:
        plot_transition_network(sec)
    print("\nDone.")
