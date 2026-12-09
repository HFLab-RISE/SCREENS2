"""
plot_aoi_dwell_group_by_phase_risky_only.py
Group-level AOI dwell time split by driving phase (Pre-planning / Planning /
Intersection), restricted to RISKY-BY-DESIGN intersection segments only
(designed_risk == 1 in designed_risky_intersections.csv).

Phase 3 (Between) rows are excluded both from the denominator and numerator.

Denominator for each phase = total time in that phase, within risky segments
only (capped inter-sample sum).

Output:
    TP data/Simplified/GROUP_aoi_dwell_by_phase_risky_only.png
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
MIN_GAP         = 10

# ---------------------------------------------------------------------------
# Phase definitions (phase 3 deliberately excluded)
# ---------------------------------------------------------------------------
PHASES = {
    0: "Pre-planning",
    1: "Planning",
    2: "Intersection",
}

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
# Segment helpers (identical logic to route-plot scripts)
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
    """Drop shorter end segment while len > N_INTERSECTIONS."""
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


# ---------------------------------------------------------------------------
# Core computation — risky segments only, broken down by phase
# ---------------------------------------------------------------------------
def session_aoi_pct_by_phase_risky(filepath, risk_flags):
    """
    Returns {phase_id: {aoi: pct_of_phase_time}}
    Restricted to rows that:
      (a) belong to a risky intersection segment (designed_risk == 1)
      (b) are NOT phase 3
    Denominator for each phase = time in that phase within risky segments.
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
        return {}

    ts_arr    = np.array(ts_list,  dtype=float)
    aoi_arr   = np.array(aoi_list, dtype=int)
    phase_arr = np.array(phase_list)           # string array for find_segments

    # Global median interval for gap-capping (stable across the full session)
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

    ts_risky    = ts_arr[mask]
    aoi_risky   = aoi_arr[mask]
    phase_risky = phase_arr[mask]   # still strings ("0","1","2")
    n_risky     = len(ts_risky)

    if n_risky < 2:
        return {}

    result = {}

    for phase_id, phase_label in PHASES.items():
        ph_str  = str(phase_id)
        ph_mask = (phase_risky == ph_str)
        if not np.any(ph_mask):
            continue

        ph_ts  = ts_risky[ph_mask]
        ph_aoi = aoi_risky[ph_mask]
        n      = len(ph_ts)

        # Phase denominator: capped inter-sample sum + one sample duration
        if n < 2:
            continue
        phase_ms = float(np.sum(np.minimum(np.diff(ph_ts), dt_cap))) + dt_med
        if phase_ms <= 0:
            continue

        aoi_ms = {}
        for target in list(range(1, 8)) + [-1]:
            in_aoi   = (ph_aoi == target)
            raw_runs = []
            i = 0
            while i < n:
                if in_aoi[i]:
                    j = i + 1
                    while j < n and in_aoi[j] and (ph_ts[j] - ph_ts[j - 1]) <= dt_cap:
                        j += 1
                    raw_runs.append((i, j - 1))
                    i = j
                else:
                    i += 1
            if not raw_runs:
                continue

            # Gap-fill within phase (real gaps only, not phase-break gaps)
            merged = [[raw_runs[0][0], raw_runs[0][1]]]
            for s, e in raw_runs[1:]:
                gap = ph_ts[s] - ph_ts[merged[-1][1]]
                if gap <= GAP_FILL_MS:
                    merged[-1][1] = e
                else:
                    merged.append([s, e])

            total = 0.0
            for s, e in merged:
                seg = ph_ts[s:e + 1]
                dur = float(np.sum(np.minimum(np.diff(seg), dt_cap))) if e > s else 0.0
                if dur >= MIN_DUR_MS:
                    total += dur
            if total > 0:
                aoi_ms[target] = total

        pct = {aoi: ms / phase_ms * 100 for aoi, ms in aoi_ms.items()}
        if pct:
            result[phase_id] = pct

    return result


# ---------------------------------------------------------------------------
# Data collection across all TPs
# ---------------------------------------------------------------------------
def collect_group_data(tp_dirs):
    values = {
        ph: {c: {a: [] for a in AOI_ORDER} for c in COND_ORDER}
        for ph in PHASES
    }
    tp_names = []

    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)

        cond_data = {}
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = detect_condition(fp.name)
            if cond is None or cond in cond_data:
                continue
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            phase_pcts = session_aoi_pct_by_phase_risky(str(fp), risk_flags)
            if phase_pcts:
                cond_data[cond] = phase_pcts

        if not cond_data:
            continue
        tp_names.append(tp_dir.name)

        for cond in COND_ORDER:
            entry = cond_data.get(cond)   # None = condition missing for this TP
            for phase_id in PHASES:
                # None if condition missing OR phase has no risky-segment rows
                phase_entry = entry.get(phase_id) if entry is not None else None
                for aoi in AOI_ORDER:
                    if phase_entry is None:
                        values[phase_id][cond][aoi].append(np.nan)
                    else:
                        # 0.0 is a legitimate value (no qualifying glances)
                        values[phase_id][cond][aoi].append(phase_entry.get(aoi, 0.0))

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

    print("Collecting data (risky segments only, by phase, phase 3 excluded)...")
    values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants included: {n_total}  ({', '.join(tp_names)})")

    # -----------------------------------------------------------------------
    # Figure — 3 subplots side by side (one per phase)
    # -----------------------------------------------------------------------
    n_phases = len(PHASES)
    fig, axes = plt.subplots(1, n_phases,
                             figsize=(n_phases * 7.5, 5.5),
                             sharey=True)

    n_aoi   = len(AOI_ORDER)
    n_cond  = len(COND_ORDER)
    bar_w   = 0.22
    spacing = bar_w * 1.1
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    x       = np.arange(n_aoi)
    rng     = np.random.default_rng(42)

    for ax, (phase_id, phase_label) in zip(axes, PHASES.items()):
        for ci, cond in enumerate(COND_ORDER):
            v_list = values[phase_id][cond]

            def valid(a):
                return [v for v in v_list[a] if not np.isnan(v)]

            means = np.array([np.mean(valid(a)) if valid(a) else 0.0
                              for a in AOI_ORDER])
            cis   = np.array([
                stats.t.ppf(0.975, df=len(valid(a)) - 1)
                * np.std(valid(a), ddof=1) / np.sqrt(len(valid(a)))
                if len(valid(a)) > 1 else 0.0
                for a in AOI_ORDER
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

        ax.set_title(phase_label, fontsize=12, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([AOI_LABEL[a] for a in AOI_ORDER], fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlim(-0.6, n_aoi - 0.4)
        ax.set_ylim(0, None)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
        ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
        ax.set_facecolor("#f9f9f9")

        if ax is axes[0]:
            ax.set_ylabel("Dwell time (% of phase time in risky segments)", fontsize=10)

        if ax is axes[0]:
            ax.legend(fontsize=8.5, framealpha=0.9,
                      title="Condition", title_fontsize=8.5,
                      loc="upper right")

    fig.suptitle(
        f"Dwell time per AOI by driving phase — group level  (N={n_total})  "
        "|  RISKY intersections only  .  phase 3 excluded\n"
        f"{AOI_COL}  .  gap-fill {GAP_FILL_MS} ms  .  min glance {MIN_DUR_MS} ms  "
        ".  bars = mean  .  error bars = 95% CI  .  dots = individual participants",
        fontsize=10, y=1.02
    )

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_dwell_by_phase_risky_only.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
