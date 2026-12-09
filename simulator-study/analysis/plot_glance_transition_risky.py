"""
GROUP_glance_transition_risky.py

Group-level glance transition diagram for risky intersections.
Layout: 3 rows (Baseline / Concept B / Concept A) x 3 columns (phases 0/1/2).

AOI nodes placed at spatially realistic positions (driver's FOV).
Arrow thickness and opacity encode transition frequency (% of all transitions).
Node size encodes dwell % within that phase.
Only transitions >= THRESHOLD % are drawn.

Output: TP data/Simplified/GROUP_glance_transition_risky.png
"""

import csv, os, re, sys, datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# ── Config ────────────────────────────────────────────────────────────────────

BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")
OUT_FILE  = os.path.join(SIMP_DIR, "GROUP_glance_transition_risky.png")

N_INTERSECTIONS = 10
MIN_GAP         = 10
PHASE_COL       = "Driving_Phase"
PHASES          = [0, 1, 2]
PHASE_NAMES     = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
COND_ORDER      = ["Baseline", "Concept B", "Concept A"]
GROUP_EXCLUDE   = {"TP5", "TP8"}
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"

LINE_THRESHOLD = 2.0    # % of total transitions in panel — below this, line hidden

# ── AOI definitions ───────────────────────────────────────────────────────────

AOI_IDS = [1, 2, 3, 4, 5, 6, 7]   # -1 (No AOI) excluded from layout

AOI_LABEL = {
    1:  "Center\nscreen",
    2:  "Left\nscreen",
    3:  "Right\nscreen",
    4:  "DD",
    5:  "CID",
    6:  "L.\nMirror",
    7:  "R.\nMirror",
   -1:  "No\nAOI",
}

AOI_COLOR = {
    1:  "#333333",   # dark grey     center screen  (dominant — darkest)
    2:  "#777777",   # medium grey   left screen
    3:  "#555555",   # medium-dark   right screen
    4:  "#111111",   # near-black    DD
    5:  "#666666",   # medium grey   CID
    6:  "#999999",   # light-medium  left mirror
    7:  "#bbbbbb",   # light grey    right mirror
   -1:  "#dddddd",   # very light    no AOI
}

# Spatial positions matching the user's schematic (x right, y up, both in [0,1]).
#
#   [Left screen]      [Center screen]      [Right screen]   ← top row
#  [Mirror L]   [DD]        [CID]      [Mirror R]            ← bottom row
AOI_POS = {
    2:  (0.20, 0.74),   # left screen
    1:  (0.50, 0.80),   # center screen  (largest node)
    3:  (0.80, 0.74),   # right screen
    6:  (0.08, 0.24),   # left mirror
    4:  (0.37, 0.24),   # DD
    5:  (0.56, 0.24),   # CID
    7:  (0.90, 0.24),   # right mirror
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]

def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None

def find_segments(phases, min_gap=MIN_GAP):
    raw, in_seg, seg_start = [], False, 0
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

def load_risky(path, tp_num):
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
                ts = datetime.datetime.strptime(parts[2], "%Y-%m-%d %H:%M:%S")
                rows.append((ts, int(parts[1])))
            except:
                continue
    if not rows:
        return []
    rows.sort(key=lambda r: r[0])
    sessions, current = [], [rows[0]]
    for i in range(1, len(rows)):
        if (rows[i][0] - rows[i - 1][0]).total_seconds() > 300:
            sessions.append([r[1] for r in current])
            current = [rows[i]]
        else:
            current.append(rows[i])
    sessions.append([r[1] for r in current])
    return sessions

# ── Data collection ───────────────────────────────────────────────────────────

def collect_session(filepath, risk_flags):
    """
    Returns per-phase:
      transitions: {ph: {(from, to): count}}   — RLE-based (only AOI changes)
      dwell:       {ph: {aoi: sample_count}}
    """
    ts_list, aoi_list, ph_list = [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                qual = float(row["ET_GazeDirectionQuality"])
                ts_list.append(float(row["Timestamp_ms"]))
                # tag low-quality samples as -999 (kept for phase indexing)
                aoi_list.append(int(float(row[AOI_COL])) if qual > 0.5 else -999)
                ph_list.append(row[PHASE_COL])
            except:
                continue

    ts_arr  = np.array(ts_list)
    aoi_arr = np.array(aoi_list, dtype=int)
    ph_arr  = np.array(ph_list)

    segs = trim_segments(find_segments(ph_arr))

    trans = {ph: {} for ph in PHASES}
    dwell = {ph: {} for ph in PHASES}

    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx >= len(risk_flags) or risk_flags[seg_idx] != 1:
            continue

        seg_ph  = ph_arr[s:e + 1]
        seg_aoi = aoi_arr[s:e + 1]

        for ph_id in PHASES:
            mask    = (seg_ph == str(ph_id))
            ph_aoi  = seg_aoi[mask]

            # Dwell count (skip invalid -999)
            for a in ph_aoi:
                if a != -999:
                    dwell[ph_id][a] = dwell[ph_id].get(a, 0) + 1

            # Transition count: only when AOI actually changes
            good     = ph_aoi[ph_aoi != -999]
            if len(good) < 2:
                continue
            prev = good[0]
            for curr in good[1:]:
                if curr != prev:
                    key = (prev, curr)
                    trans[ph_id][key] = trans[ph_id].get(key, 0) + 1
                    prev = curr

    return trans, dwell


def accumulate(dst_trans, dst_dwell, src_trans, src_dwell):
    for ph in PHASES:
        for k, v in src_trans[ph].items():
            dst_trans[ph][k] = dst_trans[ph].get(k, 0) + v
        for k, v in src_dwell[ph].items():
            dst_dwell[ph][k] = dst_dwell[ph].get(k, 0) + v


def collect_group():
    """Aggregate transitions + dwell across all included TPs, per condition x phase."""
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")
         and d.name not in GROUP_EXCLUDE],
        key=lambda d: _nat_key(d.name),
    )

    # group_trans[cond][ph] = {(from, to): count}
    # group_dwell[cond][ph] = {aoi: count}
    group_trans = {c: {ph: {} for ph in PHASES} for c in COND_ORDER}
    group_dwell = {c: {ph: {} for ph in PHASES} for c in COND_ORDER}

    for tp_dir in tp_dirs:
        tp_num        = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky(RISKY_CSV, tp_num)
        fps            = sorted(tp_dir.glob("*_simplified.csv"))

        seen_conds = set()
        for sess_idx, fp in enumerate(fps):
            cond = detect_condition(fp.name)
            if cond is None or cond in seen_conds:
                continue
            seen_conds.add(cond)
            rf = risky_sessions[sess_idx] if sess_idx < len(risky_sessions) else []
            t, d = collect_session(str(fp), rf)
            accumulate(group_trans[cond], group_dwell[cond], t, d)

    return group_trans, group_dwell

# ── Drawing ───────────────────────────────────────────────────────────────────

def _line_color(a, b):
    """All lines are uniform dark grey — width and alpha carry the frequency signal."""
    return "#444444"


def draw_panel(ax, trans_dict, dwell_dict, phase_name, cond_name,
               is_top_row, is_left_col):
    """Render one transition panel — undirected lines, no arrowheads."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    total_trans = max(sum(trans_dict.values()), 1)
    total_dwell = max(sum(v for k, v in dwell_dict.items() if k != -999), 1)

    # ── Aggregate directed pairs → undirected ─────────────────────────────────
    _rank = {a: i for i, a in enumerate(AOI_IDS)}
    undirected = {}
    for (fr, to), cnt in trans_dict.items():
        if fr not in AOI_POS or to not in AOI_POS:
            continue
        a, b = sorted([fr, to], key=lambda x: _rank.get(x, 99))
        undirected[(a, b)] = undirected.get((a, b), 0) + cnt

    max_pct = max((v / total_trans * 100 for v in undirected.values()), default=1.0)

    # Draw thinnest lines first so thick ones appear on top
    for (a, b), cnt in sorted(undirected.items(), key=lambda kv: kv[1]):
        pct = cnt / total_trans * 100
        if pct < LINE_THRESHOLD:
            continue

        x1, y1 = AOI_POS[a]
        x2, y2 = AOI_POS[b]

        norm  = (pct - LINE_THRESHOLD) / max(max_pct - LINE_THRESHOLD, 1e-9)
        lw    = 1.2 + 7.0 * norm       # linewidth: 1.2 → 8.2 pt
        alpha = 0.40 + 0.50 * norm     # alpha:      0.40 → 0.90

        ax.plot([x1, x2], [y1, y2],
                color=_line_color(a, b),
                linewidth=lw,
                alpha=alpha,
                solid_capstyle="round",
                zorder=3)

        # Percentage label at straight-line midpoint
        if pct >= 4.0:
            lx, ly = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(lx, ly, f"{pct:.0f}%",
                    ha="center", va="center",
                    fontsize=5.0, color="#333333", fontweight="bold",
                    zorder=8,
                    bbox=dict(boxstyle="round,pad=0.08",
                              fc="white", ec="none", alpha=0.75))

    # ── Nodes ─────────────────────────────────────────────────────────────────
    for aoi_id in AOI_IDS:
        if aoi_id not in AOI_POS:
            continue
        px, py = AOI_POS[aoi_id]
        dp = dwell_dict.get(aoi_id, 0) / total_dwell * 100

        r = max(0.025, 0.030 + 0.048 * (dp / 100) ** 0.55)

        node_fc = AOI_COLOR[aoi_id]
        # Light nodes get a visible border; dark nodes stand alone
        grey_val = int(node_fc[1:3], 16)          # 0 (black) … 255 (white)
        txt_color = "white" if grey_val < 160 else "#333333"
        ec = "#888888" if grey_val > 200 else "none"

        circle = Circle(
            (px, py), r,
            facecolor=node_fc,
            edgecolor=ec,
            linewidth=0.8, alpha=0.92, zorder=6, clip_on=False,
        )
        ax.add_patch(circle)

        ax.text(px, py, AOI_LABEL.get(aoi_id, str(aoi_id)),
                ha="center", va="center",
                fontsize=4.5, color=txt_color,
                fontweight="bold", zorder=7, linespacing=1.1)

        if dp >= 0.5:
            ax.text(px, py - r - 0.030, f"{dp:.0f}%",
                    ha="center", va="top",
                    fontsize=4.2, color="#555555",
                    zorder=7)

    # ── Row label ─────────────────────────────────────────────────────────────
    if is_left_col:
        ax.text(-0.06, 0.5, cond_name,
                transform=ax.transAxes,
                ha="right", va="center",
                fontsize=9, fontweight="bold", rotation=90)

    # ── Column header ─────────────────────────────────────────────────────────
    if is_top_row:
        ax.set_title(phase_name, fontsize=9, fontweight="bold", pad=6)

    # ── Sample count ──────────────────────────────────────────────────────────
    ax.text(0.98, 0.02, f"n={total_trans:,} transitions",
            transform=ax.transAxes,
            ha="right", va="bottom",
            fontsize=4.5, color="#aaaaaa", zorder=9)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Collecting group transitions …")
    group_trans, group_dwell = collect_group()

    # 3 rows = conditions, 3 cols = phases — clean grid, no legend column
    fig = plt.figure(figsize=(16, 15))
    fig.patch.set_facecolor("white")

    from matplotlib.gridspec import GridSpec
    gs = GridSpec(
        3, 3,
        figure=fig,
        left=0.07, right=0.97,
        top=0.93,  bottom=0.04,
        hspace=0.18, wspace=0.10,
    )

    for row_i, cond in enumerate(COND_ORDER):
        for col_i, ph in enumerate(PHASES):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.set_facecolor("#f7f8fa")

            draw_panel(
                ax, group_trans[cond][ph], group_dwell[cond][ph],
                phase_name=PHASE_NAMES[ph],
                cond_name=cond,
                is_top_row=(row_i == 0),
                is_left_col=(col_i == 0),
            )

    fig.suptitle(
        "GROUP — Glance Transitions by Phase (Risky Intersections)",
        fontsize=12, fontweight="bold", y=0.97,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\nTotal transitions per condition × phase:")
    print(f"{'':20s}  {'Pre-plan':>10}  {'Planning':>10}  {'Intersect':>10}")
    for cond in COND_ORDER:
        vals = [sum(group_trans[cond][ph].values()) for ph in PHASES]
        print(f"  {cond:<18s}  {vals[0]:>10,}  {vals[1]:>10,}  {vals[2]:>10,}")

    print(f"\nTop-5 transitions (planning phase, Baseline):")
    ph1_base = group_trans["Baseline"][1]
    total    = sum(ph1_base.values())
    top5     = sorted(ph1_base.items(), key=lambda kv: -kv[1])[:5]
    for (fr, to), cnt in top5:
        print(f"  {AOI_LABEL[fr].replace(chr(10),' '):14s} → "
              f"{AOI_LABEL[to].replace(chr(10),' '):14s}  "
              f"{cnt:4d}  ({cnt/total*100:.1f}%)")

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    fig.savefig(OUT_FILE, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved → {OUT_FILE}")


if __name__ == "__main__":
    main()
