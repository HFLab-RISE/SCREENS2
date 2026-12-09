"""
plot_aoi_dwell_group_risky_only.py
Group-level AOI dwell time restricted to RISKY-BY-DESIGN intersection
segments only (designed_risk == 1 in designed_risky_intersections.csv).
Phase 3 (Between) rows are also excluded, consistent with the _no_phase3
version.

Denominator = total time in risky segments, phases 0-2 only (capped
inter-sample sum).

Output:
    TP data/Simplified/GROUP_aoi_dwell_risky_only.png
"""

import csv
import os
import re
import numpy as np
from scipy import stats
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & parameters
# ---------------------------------------------------------------------------
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL       = "Driving_Phase"
N_INTERSECTIONS = 10
MIN_GAP         = 10   # rows; same as route-plot scripts

# ---------------------------------------------------------------------------
# AOI / condition config
# ---------------------------------------------------------------------------
AOI_ORDER = [2, 1, 3, 4, 5, 6, 7, -1]
AOI_LABEL = {
    1:  "CENTER", 2:  "LEFT",  3:  "RIGHT", 4:  "DD",
    5:  "CID",    6:  "L.MIR", 7:  "R.MIR", -1: "No AOI",
}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept A": "#ff7f0e",
    "Concept B": "#4878CF",
}

# ---------------------------------------------------------------------------
# Segment helpers  (identical logic to plot_route_phases.py)
# ---------------------------------------------------------------------------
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
    """Drop shorter end while len > N_INTERSECTIONS (handles artefacts)."""
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
            segs = segs[1:]
        else:
            segs = segs[:-1]
    return segs


# ---------------------------------------------------------------------------
# Risky-intersection loader  (same as plot_route_phases.py)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------
def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


# ---------------------------------------------------------------------------
# Core computation — risky segments only, phase 3 excluded
# ---------------------------------------------------------------------------
def session_aoi_pct_risky(filepath, risk_flags):
    """
    Returns ({aoi: pct}, total_pct, session_ms) restricted to rows that
    (a) belong to a risky intersection segment (designed_risk == 1) and
    (b) are NOT phase 3.
    """
    ts_list, aoi_list, phase_list = [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
                phase_list.append(row[PHASE_COL])
            except (ValueError, KeyError):
                continue

    if not ts_list:
        return {}, 0.0, 0.0

    ts_arr    = np.array(ts_list,  dtype=float)
    aoi_arr   = np.array(aoi_list, dtype=int)
    phase_arr = np.array(phase_list)

    # Identify the 10 intersection segments
    segs = trim_segments(find_segments(phase_arr))

    # Build row mask: risky segment + not phase 3
    mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            for i in range(s, e + 1):
                if phase_arr[i] in ("0", "1", "2"):
                    mask[i] = True

    ts_risky  = ts_arr[mask]
    aoi_risky = aoi_arr[mask]
    n         = len(ts_risky)

    if n < 2:
        return {}, 0.0, 0.0

    # Capped inter-sample intervals (use global dt_med so gaps between
    # segments are properly capped)
    dt_med     = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap     = dt_med * 3
    session_ms = float(np.sum(np.minimum(np.diff(ts_risky), dt_cap))) + dt_med

    if session_ms == 0:
        return {}, 0.0, 0.0

    # Glance detection
    aoi_ms = {}
    for target in list(range(1, 8)) + [-1]:
        in_aoi   = (aoi_risky == target)
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j] and (ts_risky[j] - ts_risky[j-1]) <= dt_cap:
                    j += 1
                raw_runs.append((i, j - 1))
                i = j
            else:
                i += 1
        if not raw_runs:
            continue

        merged = [[raw_runs[0][0], raw_runs[0][1]]]
        for s, e in raw_runs[1:]:
            if ts_risky[s] - ts_risky[merged[-1][1]] <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        total = 0.0
        for s, e in merged:
            seg = ts_risky[s:e + 1]
            dur = float(np.sum(np.minimum(np.diff(seg), dt_cap))) if e > s else 0.0
            if dur >= MIN_DUR_MS:
                total += dur
        if total > 0:
            aoi_ms[target] = total

    pct       = {aoi: ms / session_ms * 100 for aoi, ms in aoi_ms.items()}
    total_pct = sum(pct.values())
    return pct, total_pct, session_ms


# ---------------------------------------------------------------------------
# Data collection across all TPs
# ---------------------------------------------------------------------------
def collect_group_data(tp_dirs):
    values   = {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
    tp_names = []

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)

        # Session index = sort order of files (001→0, 002→1, 003→2)
        cond_data = {}
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_data:
                continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            pct, total_pct, _ = session_aoi_pct_risky(str(fp), risk_flags)
            if pct:
                cond_data[cond] = {"pct": pct, "total_pct": total_pct}

        if not cond_data:
            continue
        tp_names.append(tp_dir.name)
        for cond in COND_ORDER:
            entry = cond_data.get(cond)   # None = condition missing for this TP
            for aoi in AOI_ORDER:
                if entry is None:
                    values[cond][aoi].append(np.nan)
                else:
                    # 0.0 is legitimate (no qualifying glances in risky segments)
                    values[cond][aoi].append(entry["pct"].get(aoi, 0.0))

    return values, tp_names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    print("Collecting data (risky segments only, phase 3 excluded)...")
    values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants included: {n_total}  ({', '.join(tp_names)})")
    for cond in COND_ORDER:
        n = sum(1 for v in values[cond][AOI_ORDER[0]] if not np.isnan(v))
        print(f"  {cond}: N = {n}")

    fig, ax = plt.subplots(figsize=(13, 6))

    n_aoi   = len(AOI_ORDER)
    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    spacing = bar_w * 1.1
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    x       = np.arange(n_aoi)
    rng     = np.random.default_rng(42)

    for ci, cond in enumerate(COND_ORDER):
        def valid(a):
            return [v for v in values[cond][a] if not np.isnan(v)]

        vals_per_aoi = [valid(a) for a in AOI_ORDER]
        means = np.array([np.mean(v) if v else 0.0 for v in vals_per_aoi])
        cis   = np.array([
            stats.t.ppf(0.975, df=len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
            if len(v) > 1 else 0.0
            for v in vals_per_aoi
        ])
        n_c = len(valid(AOI_ORDER[0]))
        xc  = x + offsets[ci]

        ax.bar(xc, means,
               width=bar_w, color=COND_COLORS[cond],
               edgecolor="white", linewidth=0.5,
               label=f"{cond} (N={n_c})", zorder=3)

        ax.errorbar(xc, means, yerr=cis,
                    fmt="none", ecolor="black",
                    elinewidth=1.1, capsize=3, capthick=1.1, zorder=4)

        for ai, aoi in enumerate(AOI_ORDER):
            vals = valid(aoi)
            if not vals:
                continue
            jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
            ax.scatter(xc[ai] + jitter, vals,
                       s=18, color=COND_COLORS[cond],
                       edgecolors="white", linewidths=0.4,
                       alpha=0.7, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([AOI_LABEL[a] for a in AOI_ORDER], fontsize=10)
    ax.set_ylabel("Dwell time (% of risky-segment time)", fontsize=11)
    ax.set_xlim(-0.6, n_aoi - 0.4)
    ax.set_ylim(0, None)
    ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
    ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
    ax.set_facecolor("#f9f9f9")

    ax.set_title(
        f"Dwell time per AOI — group level  (N={n_total})  "
        "|  RISKY intersections only  ·  phase 3 excluded\n"
        f"{AOI_COL}  ·  gap-fill {GAP_FILL_MS} ms  ·  min glance {MIN_DUR_MS} ms  "
        "·  bars = mean  ·  error bars = 95% CI  ·  dots = individual participants",
        fontsize=10, pad=8
    )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper right", fontsize=9.5,
              framealpha=0.9, title="Condition", title_fontsize=9.5)

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_dwell_risky_only.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
