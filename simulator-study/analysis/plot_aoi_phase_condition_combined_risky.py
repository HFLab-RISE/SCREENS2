"""
plot_aoi_phase_condition_combined_risky.py

Bar chart with driving-phase × condition on the x-axis for LEFT / CENTER /
RIGHT AOIs at RISKY-BY-DESIGN intersections (phase 3 rows excluded).

X layout: 3 phase groups (Pre-planning | Planning | Intersection), each with
3 condition bars (Baseline / Concept B / Concept A), separated by dashed
dividers.

Pairwise paired t-tests between condition pairs within each phase;
Bonferroni-corrected for 3 pairs per phase×AOI.

Prints full t/p table to console.

Output:
    TP data/Simplified/GROUP_aoi_phase_condition_risky.png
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
import matplotlib.patches as mpatches
from pathlib import Path

# ── Paths & parameters ────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"
PHASE_COL       = "Driving_Phase"
N_INTERSECTIONS = 10
MIN_GAP         = 10

# ── AOIs to include ───────────────────────────────────────────────────────────
PLOT_AOIS = [2, 1, 3]          # LEFT, CENTER, RIGHT
AOI_TITLE = {2: "LEFT", 1: "CENTER", 3: "RIGHT"}

# ── Phases (3 excluded by design) ────────────────────────────────────────────
PHASES = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}

# ── Conditions ────────────────────────────────────────────────────────────────
COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_SHORT  = {"Baseline": "BL", "Concept B": "CB", "Concept A": "CA"}
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

# ── Pairwise comparisons (Bonferroni × 3) ────────────────────────────────────
PAIRS = [
    ("Baseline",  "Concept B"),   # level 0 – left-adjacent
    ("Concept B", "Concept A"),   # level 1 – right-adjacent
    ("Baseline",  "Concept A"),   # level 2 – spanning full group
]
N_PAIRS = len(PAIRS)


# ── Segment helpers (same as all other scripts) ───────────────────────────────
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


def _nat_key(s):
    return [int(c) if c.isdigit() else c.lower()
            for c in re.split(r"(\d+)", s)]


def detect_condition(fname):
    fl = fname.lower()
    if "concepta" in fl or "concept_a" in fl: return "Concept A"
    if "conceptb" in fl or "concept_b" in fl: return "Concept B"
    if "baseline" in fl:                       return "Baseline"
    return None


# ── Core computation (identical to by_phase_risky_only) ───────────────────────
def session_aoi_pct_by_phase_risky(filepath, risk_flags):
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
    phase_arr = np.array(phase_list)

    dt_med = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap = dt_med * 3
    segs   = trim_segments(find_segments(phase_arr))

    mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            for i in range(s, e + 1):
                if phase_arr[i] in ("0", "1", "2"):
                    mask[i] = True

    ts_sel    = ts_arr[mask]
    aoi_sel   = aoi_arr[mask]
    phase_sel = phase_arr[mask]

    if len(ts_sel) < 2:
        return {}

    result = {}
    for phase_id in PHASES:
        ph_str  = str(phase_id)
        ph_mask = (phase_sel == ph_str)
        if not np.any(ph_mask):
            continue

        ph_ts  = ts_sel[ph_mask]
        ph_aoi = aoi_sel[ph_mask]
        n      = len(ph_ts)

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

            merged = [[raw_runs[0][0], raw_runs[0][1]]]
            for s, e in raw_runs[1:]:
                if ph_ts[s] - ph_ts[merged[-1][1]] <= GAP_FILL_MS:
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


# ── Data collection ───────────────────────────────────────────────────────────
def collect_group_data(tp_dirs):
    values = {
        ph: {c: {a: [] for a in PLOT_AOIS} for c in COND_ORDER}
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
            entry = cond_data.get(cond)
            for phase_id in PHASES:
                phase_entry = entry.get(phase_id) if entry is not None else None
                for aoi in PLOT_AOIS:
                    if phase_entry is None:
                        values[phase_id][cond][aoi].append(np.nan)
                    else:
                        values[phase_id][cond][aoi].append(phase_entry.get(aoi, 0.0))

    return values, tp_names


# ── Statistics ────────────────────────────────────────────────────────────────
def paired_ttest(v1, v2):
    """Paired t-test, pairwise-deletes NaN rows. Returns (t, p, n)."""
    a1, a2 = np.array(v1, dtype=float), np.array(v2, dtype=float)
    ok = ~(np.isnan(a1) | np.isnan(a2))
    n  = int(ok.sum())
    if n < 3:
        return np.nan, np.nan, n
    t, p = stats.ttest_rel(a1[ok], a2[ok])
    return float(t), float(p), n


def stars(p_corr):
    if np.isnan(p_corr): return "—"
    if p_corr < 0.001:   return "***"
    if p_corr < 0.01:    return "**"
    if p_corr < 0.05:    return "*"
    return "n.s."


# ── Bracket drawing ───────────────────────────────────────────────────────────
def draw_bracket(ax, x1, x2, y_top, label, tick_h, fs=7.5):
    ax.plot([x1, x1, x2, x2],
            [y_top - tick_h, y_top, y_top, y_top - tick_h],
            lw=0.85, color="black", clip_on=False)
    is_sig = label not in ("n.s.", "—")
    ax.text((x1 + x2) / 2, y_top + tick_h * 0.3, label,
            ha="center", va="bottom", fontsize=fs, clip_on=False,
            color="black" if is_sig else "#666666",
            fontweight="bold" if is_sig else "normal")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    print("Collecting data (risky, phase 3 excluded)...")
    values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"N = {n_total}  ({', '.join(tp_names)})\n")

    # ── X position helper ─────────────────────────────────────────────────────
    # Phase groups at offsets 0, 4, 8  (bar width ~0.7, gap of 1 between groups)
    PH_OFF = {0: 0, 1: 4, 2: 8}
    C_OFF  = {c: i for i, c in enumerate(COND_ORDER)}

    def xp(ph, c):
        return PH_OFF[ph] + C_OFF[c]

    BAR_W = 0.70
    rng   = np.random.default_rng(42)

    # ── Pre-compute means, CIs, valid values ──────────────────────────────────
    means = {}
    cis   = {}
    vals  = {}
    for aoi in PLOT_AOIS:
        for ph in PHASES:
            for c in COND_ORDER:
                raw = [x for x in values[ph][c][aoi] if not np.isnan(x)]
                m   = float(np.mean(raw)) if raw else 0.0
                ci  = (stats.t.ppf(0.975, df=len(raw) - 1)
                       * np.std(raw, ddof=1) / np.sqrt(len(raw))
                       if len(raw) > 1 else 0.0)
                means[(aoi, ph, c)] = m
                cis[(aoi, ph, c)]   = ci
                vals[(aoi, ph, c)]  = raw

    # ── Figure — one subplot per AOI, independent y scales ───────────────────
    fig, axes = plt.subplots(1, len(PLOT_AOIS),
                             figsize=(len(PLOT_AOIS) * 6.8, 6.0),
                             sharey=False)

    print(f"{'AOI':<8} {'Phase':<16} {'Pair':<28} {'t':>7} {'p_raw':>8} "
          f"{'p_corr':>8} {'n':>4}  sig")
    print("-" * 90)

    for ax, aoi in zip(axes, PLOT_AOIS):

        # Data range for this subplot
        y_data_max = max(
            means[(aoi, ph, c)] + cis[(aoi, ph, c)]
            for ph in PHASES for c in COND_ORDER
        )
        if y_data_max == 0:
            y_data_max = 1.0
        tick_h = y_data_max * 0.022

        # ── Bars ─────────────────────────────────────────────────────────────
        for ph in PHASES:
            for c in COND_ORDER:
                x  = xp(ph, c)
                m  = means[(aoi, ph, c)]
                ci = cis[(aoi, ph, c)]
                v  = vals[(aoi, ph, c)]
                ax.bar(x, m, width=BAR_W,
                       color=COND_COLORS[c], edgecolor="white", linewidth=0.5,
                       label=c if ph == 0 else "_nolegend_", zorder=3)
                if ci > 0:
                    ax.errorbar(x, m, yerr=ci, fmt="none", ecolor="black",
                                elinewidth=1.0, capsize=3, capthick=1.0, zorder=4)
                if v:
                    jit = rng.uniform(-BAR_W * 0.28, BAR_W * 0.28, size=len(v))
                    ax.scatter(x + jit, v, s=16, color=COND_COLORS[c],
                               edgecolors="white", linewidths=0.4,
                               alpha=0.7, zorder=5)

        # ── Significance brackets ─────────────────────────────────────────────
        step = y_data_max * 0.11   # vertical gap between bracket levels

        max_bracket_y = 0.0
        for ph in PHASES:
            ph_top = max(means[(aoi, ph, c)] + cis[(aoi, ph, c)]
                         for c in COND_ORDER)
            base   = ph_top * 1.06 + tick_h

            for lvl, (c1, c2) in enumerate(PAIRS):
                v1 = values[ph][c1][aoi]
                v2 = values[ph][c2][aoi]
                t, p_raw, n = paired_ttest(v1, v2)
                p_corr = (min(p_raw * N_PAIRS, 1.0)
                          if not np.isnan(p_raw) else np.nan)
                label  = stars(p_corr)

                y_br = base + lvl * step
                draw_bracket(ax, xp(ph, c1), xp(ph, c2), y_br, label, tick_h)
                max_bracket_y = max(max_bracket_y, y_br)

                p_raw_str  = f"{p_raw:.4f}"  if not np.isnan(p_raw)  else "   n/a"
                p_corr_str = f"{p_corr:.4f}" if not np.isnan(p_corr) else "   n/a"
                t_str      = f"{t:+.3f}"     if not np.isnan(t)      else "    n/a"
                print(f"{AOI_TITLE[aoi]:<8} {PHASES[ph]:<16} "
                      f"{c1+' vs '+c2:<28} {t_str:>7} {p_raw_str:>8} "
                      f"{p_corr_str:>8} {n:>4}  {label}")

        # ── Y limit ───────────────────────────────────────────────────────────
        ax.set_ylim(0, (max_bracket_y + tick_h * 2) * 1.06)

        # ── X axis labels ─────────────────────────────────────────────────────
        xticks  = [xp(ph, c) for ph in PHASES for c in COND_ORDER]
        xlabels = [COND_SHORT[c] for ph in PHASES for c in COND_ORDER]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9)

        # Phase group labels below the tick labels
        for ph, ph_label in PHASES.items():
            cx = PH_OFF[ph] + 1   # center of the 3 bars (0+1=1, 4+1=5, 8+1=9)
            ax.annotate(ph_label,
                        xy=(cx, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -36), textcoords="offset points",
                        ha="center", va="top", fontsize=9.5, fontweight="bold",
                        annotation_clip=False)

        # Vertical dividers between phase groups
        for gx in [3.0, 7.0]:
            ax.axvline(gx, color="#bbbbbb", lw=1.0, ls="--", zorder=1)

        ax.set_xlim(-0.7, 10.7)
        ax.set_title(AOI_TITLE[aoi], fontsize=13, fontweight="bold", pad=8)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
        ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
        ax.set_facecolor("#f9f9f9")
        for sp in ax.spines.values():
            sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.8)

        if ax is axes[0]:
            ax.set_ylabel("Dwell time (% of risky-segment phase time)", fontsize=10)

    # ── Legend ────────────────────────────────────────────────────────────────
    handles = [mpatches.Patch(color=COND_COLORS[c], label=c) for c in COND_ORDER]
    axes[-1].legend(handles=handles, fontsize=9, framealpha=0.9,
                    title="Condition", title_fontsize=9, loc="upper right")

    fig.suptitle(
        f"AOI dwell time — RISKY intersections only  |  phase 3 excluded  |  N = {n_total}\n"
        f"Brackets: paired t-test, Bonferroni x{N_PAIRS}  |  "
        "*** p<0.001   ** p<0.01   * p<0.05   n.s. not significant",
        fontsize=10, y=1.01
    )

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_phase_condition_risky.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
