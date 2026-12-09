"""
plot_aoi_dwell_per_condition_risky_only.py
Identical to plot_aoi_dwell_per_condition_no_phase3.py but further restricted
to RISKY-BY-DESIGN intersection segments only (designed_risk == 1 in
designed_risky_intersections.csv).

Phase 3 (Between) rows are excluded.
Denominator = total time in risky segments, phases 0-2 only (capped
inter-sample sum).

Output:
    TP data/Simplified/ALL_aoi_dwell_per_condition_risky_only.png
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

# ---------------------------------------------------------------------------
# Paths & parameters
# ---------------------------------------------------------------------------
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
AOI_DESC  = os.path.join(BASE, "AOI descriptions.txt")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL       = "Driving_Phase"
N_INTERSECTIONS = 10
MIN_GAP         = 10
LOW_COV_THRESH  = 80.0   # % — flag if total dwell < this

# ---------------------------------------------------------------------------
# AOI / condition config
# ---------------------------------------------------------------------------
AOI_ORDER = [2, 1, 3, 4, 5, 6, 7, -1]
AOI_SHORT = {
    1:  "CENTER", 2:  "LEFT",  3:  "RIGHT", 4:  "DD",
    5:  "CID",    6:  "L.MIR", 7:  "R.MIR", -1: "No AOI",
}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept A": "#ff7f0e",
    "Concept B": "#4878CF",
}

FLAG_MISSING = dict(bg="#ffe5e5", border="#cc0000", lw=2.2)
FLAG_LOW_COV = dict(bg="#fff4e0", border="#e07800", lw=2.2)

# ---------------------------------------------------------------------------
# Segment helpers (identical to route-plot scripts)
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
    segs = list(segs)
    while len(segs) > N_INTERSECTIONS:
        if segs[0][1] - segs[0][0] <= segs[-1][1] - segs[-1][0]:
            segs = segs[1:]
        else:
            segs = segs[:-1]
    return segs


# ---------------------------------------------------------------------------
# Risky-intersection loader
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


def load_aoi_names(path):
    names = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "=" not in line:
                    continue
                label, _, idx_str = line.partition("=")
                try:
                    names[int(idx_str.strip())] = label.strip()
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    names[-1] = "Unclassified"
    return names


# ---------------------------------------------------------------------------
# Glance detection — risky segments only, phase 3 excluded
# Returns ({aoi: pct}, total_pct, session_ms)
# ---------------------------------------------------------------------------
def session_aoi_pct_risky(filepath, risk_flags):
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

    # Global median interval for stable gap-capping
    dt_med = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap = dt_med * 3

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

    session_ms = float(np.sum(np.minimum(np.diff(ts_risky), dt_cap))) + dt_med
    if session_ms == 0:
        return {}, 0.0, 0.0

    aoi_ms = {}
    for target in list(range(1, 8)) + [-1]:
        in_aoi   = (aoi_risky == target)
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j] and (ts_risky[j] - ts_risky[j - 1]) <= dt_cap:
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
# Per-TP data collection
# ---------------------------------------------------------------------------
def tp_condition_pcts(tp_dir, risky_sessions):
    result = {}
    for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
        cond = detect_condition(fp.name)
        if cond is None or cond in result:
            continue
        risk_flags = (risky_sessions[sess_idx]
                      if sess_idx < len(risky_sessions) else [])
        pct, total_pct, _ = session_aoi_pct_risky(str(fp), risk_flags)
        if pct:
            result[cond] = {"pct": pct, "total_pct": total_pct}
    return result


def assess_flags(cond_data):
    expected = set(COND_ORDER)
    present  = set(cond_data.keys())
    missing  = sorted(expected - present)
    low_cov  = sorted(c for c, d in cond_data.items()
                      if d["total_pct"] < LOW_COV_THRESH)
    return missing, low_cov


def highlight_ax(ax, missing, low_cov):
    if not missing and not low_cov:
        return
    cfg = FLAG_MISSING if missing else FLAG_LOW_COV
    ax.set_facecolor(cfg["bg"])
    for spine in ax.spines.values():
        spine.set_edgecolor(cfg["border"])
        spine.set_linewidth(cfg["lw"])
    lines = []
    if missing:
        lines.append(f"Missing: {', '.join(missing)}")
    for c in low_cov:
        lines.append(f"Low ET: {c}")
    ax.text(0.98, 0.97, "\n".join(lines),
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5,
            color=FLAG_MISSING["border"] if missing else FLAG_LOW_COV["border"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      alpha=0.75, linewidth=0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    load_aoi_names(AOI_DESC)

    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    all_data = []
    flag_log = []

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)
        cond_data      = tp_condition_pcts(tp_dir, risky_sessions)

        if not cond_data:
            print(f"  Skipping {tp_dir.name}: no usable sessions")
            continue

        missing, low_cov = assess_flags(cond_data)
        all_data.append((tp_dir.name, cond_data, missing, low_cov))

        status = []
        if missing:
            status.append(f"MISSING {missing}")
        for c in low_cov:
            status.append(f"LOW_ET {c} ({cond_data[c]['total_pct']:.1f}%)")
        tag = "  [" + "  ".join(status) + "]" if status else ""
        print(f"  {tp_dir.name}: {sorted(cond_data.keys())}{tag}")
        if status:
            flag_log.append((tp_dir.name, status))

    n_tp = len(all_data)
    if n_tp == 0:
        print("No data found.")
        return

    ncols     = 4
    nrows     = (n_tp + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4.8, nrows * 3.6),
                             sharey=True)
    axes_flat = np.array(axes).flatten()

    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    x       = np.arange(len(AOI_ORDER))
    spacing = bar_w * 1.08
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing

    for ax_i, (tp_name, cond_data, missing, low_cov) in enumerate(all_data):
        ax = axes_flat[ax_i]

        for ci, cond in enumerate(COND_ORDER):
            entry = cond_data.get(cond)
            pct   = entry["pct"] if entry else {}
            vals  = [pct.get(aoi_id, 0.0) for aoi_id in AOI_ORDER]
            hatch = "////" if entry is None else None
            color = COND_COLORS[cond] if entry is not None else "#dddddd"
            ax.bar(x + offsets[ci], vals,
                   width=bar_w, color=color,
                   hatch=hatch, edgecolor="white", linewidth=0.4,
                   label=cond)

        ax.set_title(tp_name, fontsize=10, fontweight="bold", pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([AOI_SHORT.get(a, str(a)) for a in AOI_ORDER],
                           fontsize=7.5, rotation=35, ha="right")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlim(-0.55, len(AOI_ORDER) - 0.45)
        ax.grid(axis="y", alpha=0.35, linewidth=0.6, zorder=0)
        ax.set_facecolor("#f9f9f9")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)
        highlight_ax(ax, missing, low_cov)

        if ax_i % ncols == 0:
            ax.set_ylabel("Dwell time (% of risky-segment time)", fontsize=8)

    for ax_i in range(n_tp, len(axes_flat)):
        axes_flat[ax_i].set_visible(False)

    fig.suptitle(
        "Dwell time per AOI  |  RISKY intersections only  |  phase 3 excluded\n"
        f"per participant  |  {AOI_COL}  |  "
        f"glance threshold {MIN_DUR_MS} ms  |  gap fill {GAP_FILL_MS} ms",
        fontsize=12, y=1.01
    )

    cond_handles = [mpatches.Patch(color=COND_COLORS[c], label=c)
                    for c in COND_ORDER]
    flag_handles = [
        mpatches.Patch(facecolor=FLAG_MISSING["bg"],
                       edgecolor=FLAG_MISSING["border"], linewidth=1.5,
                       label="Missing condition"),
        mpatches.Patch(facecolor=FLAG_LOW_COV["bg"],
                       edgecolor=FLAG_LOW_COV["border"], linewidth=1.5,
                       label=f"Low ET coverage (< {LOW_COV_THRESH:.0f}%)"),
    ]
    fig.legend(
        handles=cond_handles + [plt.Line2D([], [], linestyle="none")] + flag_handles,
        loc="lower center", ncol=5, fontsize=9.5, framealpha=0.95,
        bbox_to_anchor=(0.5, -0.03),
        title="Condition  /  Data-quality flags", title_fontsize=9.5,
    )

    out_path = os.path.join(SIMP_DIR, "ALL_aoi_dwell_per_condition_risky_only.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")

    if flag_log:
        print("\n=== Flagged participants ===")
        for tp_name, issues in flag_log:
            print(f"  {tp_name}: {' | '.join(issues)}")
    else:
        print("\nNo data-quality flags raised.")


if __name__ == "__main__":
    main()
