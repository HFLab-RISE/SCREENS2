"""
plot_aoi_phase_contrasts_risky.py

Bar chart (phase groups × condition bars) for LEFT / CENTER / RIGHT AOIs at
RISKY-BY-DESIGN intersections (phase 3 excluded).

Statistical annotation: pairwise Phase contrasts (follow-up to significant
Phase main effect in rmANOVA).  Each contrast averages across the three
conditions per participant before testing, so it correctly reflects the
Phase main effect rather than a Phase × Condition interaction.

Holm step-down correction for 3 phase pairs per AOI.
Effect size: Cohen's dz (mean difference / SD of differences).
No condition-pair brackets are drawn.

Output:
    TP data/Simplified/GROUP_aoi_phase_contrasts_risky.png
"""

import csv
import os
import re
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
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

PLOT_AOIS = [2, 1, 3]
AOI_TITLE = {2: "LEFT", 1: "CENTER", 3: "RIGHT"}

PHASES     = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
PHASE_ABB  = {0: "Pre-plan", 1: "Planning", 2: "Intersect."}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_SHORT  = {"Baseline": "BL", "Concept B": "CB", "Concept A": "CA"}
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

# Phase pairs for pairwise contrasts (follow-up to Phase main effect)
PHASE_PAIRS = [(0, 1), (1, 2), (0, 2)]   # Pre-plan/Plan, Plan/Inter, Pre-plan/Inter


# ── Segment / risky helpers ───────────────────────────────────────────────────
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


# ── Core computation ──────────────────────────────────────────────────────────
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
    dt_med    = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap    = dt_med * 3
    segs      = trim_segments(find_segments(phase_arr))
    mask      = np.zeros(len(ts_arr), dtype=bool)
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


# ── Phase contrast statistics ─────────────────────────────────────────────────
def participant_phase_means(values, aoi):
    """
    For each participant, average across their available conditions per phase.
    Returns {phase_id: np.array of length n_tp, with NaN where no data}.
    This correctly operationalises the Phase main effect (collapsed over Condition).
    """
    n_tp = len(values[0][COND_ORDER[0]][aoi])
    ph_means = {}
    for ph in PHASES:
        row = []
        for i in range(n_tp):
            cond_vals = [values[ph][c][aoi][i] for c in COND_ORDER
                         if not np.isnan(values[ph][c][aoi][i])]
            row.append(np.mean(cond_vals) if cond_vals else np.nan)
        ph_means[ph] = np.array(row)
    return ph_means


def phase_paired_ttest(a1, a2):
    """
    Paired t-test with pairwise NaN deletion.
    Returns (t, p, dz, n) where dz = Cohen's dz (mean_diff / SD_diff).
    """
    ok = ~(np.isnan(a1) | np.isnan(a2))
    n  = int(ok.sum())
    if n < 3:
        return np.nan, np.nan, np.nan, n
    diff = a1[ok] - a2[ok]
    t, p = stats.ttest_rel(a1[ok], a2[ok])
    dz   = float(np.mean(diff) / np.std(diff, ddof=1))
    return float(t), float(p), dz, n


def holm_adjust(p_values):
    """
    Holm step-down correction for a list of p-values.
    Returns array of adjusted p-values (same order as input).
    NaN inputs are passed through as NaN.
    """
    arr   = np.array(p_values, dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() == 0:
        return arr.copy()
    # run multipletests only on non-NaN subset, then reinsert
    _, p_adj_valid, _, _ = multipletests(arr[valid], alpha=0.05, method="holm")
    result = arr.copy()
    result[valid] = p_adj_valid
    return result


def stars(p_adj):
    if np.isnan(p_adj): return "—"
    if p_adj < 0.001:   return "***"
    if p_adj < 0.01:    return "**"
    if p_adj < 0.05:    return "*"
    return "n.s."


# ── Bracket drawing ───────────────────────────────────────────────────────────
def draw_bracket(ax, x1, x2, y, label, tick_h, col="black", fs=8.0):
    ax.plot([x1, x1, x2, x2],
            [y - tick_h, y, y, y - tick_h],
            lw=0.9, color=col, clip_on=False)
    is_sig = label not in ("n.s.", "—")
    ax.text((x1 + x2) / 2, y + tick_h * 0.3, label,
            ha="center", va="bottom", fontsize=fs, clip_on=False,
            color=col if is_sig else "#666666",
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

    # ── X layout: phase groups at 0-2, 4-6, 8-10; condition bars within ───────
    PH_OFF  = {0: 0, 1: 4, 2: 8}
    C_OFF   = {c: i for i, c in enumerate(COND_ORDER)}
    PH_CTR  = {ph: PH_OFF[ph] + 1 for ph in PHASES}   # center x of each group

    BAR_W = 0.70
    rng   = np.random.default_rng(42)

    # ── Pre-compute bar means/CIs/vals ────────────────────────────────────────
    means = {}; cis = {}; vals = {}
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

    # ── Console header ────────────────────────────────────────────────────────
    print(f"{'AOI':<8} {'Phase contrast':<30} {'t':>7} {'p_raw':>8} "
          f"{'p_holm':>8} {'dz':>6} {'n':>4}  sig")
    print("-" * 82)

    fig, axes = plt.subplots(1, len(PLOT_AOIS),
                             figsize=(len(PLOT_AOIS) * 6.8, 6.2),
                             sharey=False)

    for ax, aoi in zip(axes, PLOT_AOIS):

        # ── Bars ──────────────────────────────────────────────────────────────
        for ph in PHASES:
            for c in COND_ORDER:
                x  = PH_OFF[ph] + C_OFF[c]
                m  = means[(aoi, ph, c)]
                ci = cis[(aoi, ph, c)]
                v  = vals[(aoi, ph, c)]
                ax.bar(x, m, width=BAR_W,
                       color=COND_COLORS[c], edgecolor="white", linewidth=0.5,
                       label=c if ph == 0 else "_nolegend_", zorder=3)
                ax.text(x, m, f"{m:.1f}",
                        ha="center", va="bottom", fontsize=6.0,
                        fontweight="bold", color="black", zorder=6)
                if ci > 0:
                    ax.errorbar(x, m, yerr=ci, fmt="none", ecolor="black",
                                elinewidth=1.0, capsize=3, capthick=1.0, zorder=4)
                if v:
                    jit = rng.uniform(-BAR_W * 0.28, BAR_W * 0.28, size=len(v))
                    ax.scatter(x + jit, v, s=16, color=COND_COLORS[c],
                               edgecolors="white", linewidths=0.4,
                               alpha=0.7, zorder=5)

        # ── Phase contrast statistics ──────────────────────────────────────────
        ph_means = participant_phase_means(values, aoi)

        y_data_max = max(
            means[(aoi, ph, c)] + cis[(aoi, ph, c)]
            for ph in PHASES for c in COND_ORDER
        )
        if y_data_max == 0:
            y_data_max = 1.0

        tick_h = y_data_max * 0.022
        step   = y_data_max * 0.13

        # Two bracket levels:
        #   Level 0 (lower):  adjacent pairs  (0,1) and (1,2) — no overlap
        #   Level 1 (higher): spanning pair   (0,2)
        LEVEL = {(0, 1): 0, (1, 2): 0, (0, 2): 1}

        base_y   = y_data_max * 1.07 + tick_h
        max_br_y = base_y

        # Compute raw stats for all pairs, then apply Holm to the 3 p-values
        raw_stats = {}
        for ph1, ph2 in PHASE_PAIRS:
            t, p_raw, dz, n = phase_paired_ttest(ph_means[ph1], ph_means[ph2])
            raw_stats[(ph1, ph2)] = (t, p_raw, dz, n)

        p_raws = [raw_stats[pair][1] for pair in PHASE_PAIRS]
        p_holm = holm_adjust(p_raws)   # same order as PHASE_PAIRS

        contrast_results = {}
        for i, (ph1, ph2) in enumerate(PHASE_PAIRS):
            t, p_raw, dz, n = raw_stats[(ph1, ph2)]
            p_h   = p_holm[i]
            label = stars(p_h)
            contrast_results[(ph1, ph2)] = (t, p_raw, p_h, dz, n, label)

            t_str   = f"{t:+.3f}"  if not np.isnan(t)     else "    n/a"
            pr_str  = f"{p_raw:.4f}" if not np.isnan(p_raw) else "   n/a"
            ph_str  = f"{p_h:.4f}"  if not np.isnan(p_h)   else "   n/a"
            dz_str  = f"{dz:+.3f}" if not np.isnan(dz)    else "    n/a"
            cname   = f"{PHASE_ABB[ph1]} vs {PHASE_ABB[ph2]}"
            print(f"{AOI_TITLE[aoi]:<8} {cname:<30} {t_str:>7} "
                  f"{pr_str:>8} {ph_str:>8} {dz_str:>6} {n:>4}  {label}")

        # ── Draw phase brackets ────────────────────────────────────────────────
        for ph1, ph2 in PHASE_PAIRS:
            _, _, _, _, _, label = contrast_results[(ph1, ph2)]
            lvl  = LEVEL[(ph1, ph2)]
            y_br = base_y + lvl * step
            draw_bracket(ax, PH_CTR[ph1], PH_CTR[ph2], y_br, label, tick_h)
            max_br_y = max(max_br_y, y_br)

        ax.set_ylim(0, (max_br_y + tick_h * 2 + step * 0.3) * 1.05)

        # ── X-axis labels ─────────────────────────────────────────────────────
        xticks  = [PH_OFF[ph] + C_OFF[c] for ph in PHASES for c in COND_ORDER]
        xlabels = [COND_SHORT[c]          for ph in PHASES for c in COND_ORDER]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9)

        # Bold phase group labels below tick labels
        for ph, ph_label in PHASES.items():
            ax.annotate(ph_label,
                        xy=(PH_CTR[ph], 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -36), textcoords="offset points",
                        ha="center", va="top", fontsize=10, fontweight="bold",
                        annotation_clip=False)

        # Dashed dividers between phase groups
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

        print()

    # ── Legend ────────────────────────────────────────────────────────────────
    cond_handles = [mpatches.Patch(color=COND_COLORS[c], label=c) for c in COND_ORDER]
    axes[-1].legend(handles=cond_handles, fontsize=9, framealpha=0.9,
                    title="Condition", title_fontsize=9, loc="upper right")

    fig.suptitle(
        f"AOI dwell time — RISKY intersections, phase 3 excluded  |  N = {n_total}\n"
        "Phase contrasts (main effect follow-up): paired t-test on condition-averaged "
        "values, Holm correction  |  *** p<0.001   ** p<0.01   * p<0.05   n.s.",
        fontsize=10, y=1.01
    )

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_phase_contrasts_risky.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
