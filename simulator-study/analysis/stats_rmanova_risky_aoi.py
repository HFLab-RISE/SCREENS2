"""
stats_rmanova_risky_aoi.py
Repeated-measures ANOVA on AOI dwell time at RISKY-BY-DESIGN intersections.

Design
------
Data: dwell % per participant × condition × phase, restricted to risky
      segments (designed_risk == 1), phase 3 excluded.
Factors (all within-subjects):
  Condition  — 3 levels: Baseline, Concept B, Concept A
  Phase      — 3 levels: Pre-planning (0), Planning (1), Intersection (2)

Analyses
--------
Separate 2-way rmANOVA (Condition × Phase) for each of CENTER, LEFT, RIGHT.
Each AOI is treated as a distinct dependent variable; no cross-AOI
correction is applied (consistent with standard practice in behavioural /
ET research where multiple DVs are tested independently).

Within each ANOVA:
  • Greenhouse-Geisser correction applied where sphericity is violated (ε < 1)
  • Holm-corrected pairwise follow-ups on significant main effects /
    interaction

Outputs
-------
  TP data/Simplified/STATS_rmanova_risky_aoi.txt   — full results log
  TP data/Simplified/STATS_rmanova_risky_aoi.csv   — long-format data
  TP data/Simplified/STATS_rmanova_table.png       — summary table (PNG)
  TP data/Simplified/STATS_rmanova_summary.png     — bar-chart figure
"""

import csv
import io
import os
import re
import sys
import warnings
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import pingouin as pg
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Paths & parameters ────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

GAP_FILL_MS     = 100
MIN_DUR_MS      = 150
AOI_COL         = "ET_EstimatedIntersection_ObjectIndex"
N_INTERSECTIONS = 10
MIN_GAP         = 10
ALPHA           = 0.05

PHASES     = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
FOCUS_AOIS = {1: "CENTER", 2: "LEFT", 3: "RIGHT"}

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

AOI_COLORS = {
    "LEFT":   "#dce8fb",
    "CENTER": "#dff0d8",
    "RIGHT":  "#fef3cd",
}


# ── Data extraction ───────────────────────────────────────────────────────────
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
        if (rows[i][0] - rows[i - 1][0]).total_seconds() > 300:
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


def session_aoi_pct_by_phase_risky(filepath, risk_flags):
    ts_list, aoi_list, phase_list = [], [], []
    with open(filepath, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["Timestamp_ms"]))
                aoi_list.append(int(float(row[AOI_COL])))
                phase_list.append(row["Driving_Phase"])
            except (ValueError, KeyError):
                continue
    if not ts_list:
        return {}

    ts_arr    = np.array(ts_list,  dtype=float)
    aoi_arr   = np.array(aoi_list, dtype=int)
    phase_arr = np.array(phase_list)
    dt_med    = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else 16.7
    dt_cap    = dt_med * 3

    segs = trim_segments(find_segments(phase_arr))
    mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            for i in range(s, e + 1):
                if phase_arr[i] in ("0", "1", "2"):
                    mask[i] = True

    ts_r    = ts_arr[mask]
    aoi_r   = aoi_arr[mask]
    phase_r = phase_arr[mask]
    if len(ts_r) < 2:
        return {}

    result = {}
    for phase_id in PHASES:
        ph_mask = (phase_r == str(phase_id))
        if not np.any(ph_mask):
            continue
        ph_ts  = ts_r[ph_mask]
        ph_aoi = aoi_r[ph_mask]
        n      = len(ph_ts)
        if n < 2:
            continue
        phase_ms = float(np.sum(np.minimum(np.diff(ph_ts), dt_cap))) + dt_med
        if phase_ms <= 0:
            continue
        aoi_ms = {}
        for target in list(FOCUS_AOIS.keys()) + list(range(4, 8)) + [-1]:
            in_aoi   = (ph_aoi == target)
            raw_runs = []
            i = 0
            while i < n:
                if in_aoi[i]:
                    j = i + 1
                    while j < n and in_aoi[j] and (ph_ts[j] - ph_ts[j - 1]) <= dt_cap:
                        j += 1
                    raw_runs.append((i, j - 1)); i = j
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


def build_dataframe(tp_dirs):
    records = []
    for tp_dir in tp_dirs:
        tp_num         = int(tp_dir.name.replace("TP", ""))
        risky_sessions = load_risky_intersections(RISKY_CSV, tp_num)
        seen_conds     = set()
        for sess_idx, fp in enumerate(sorted(tp_dir.glob("*_simplified.csv"))):
            cond = detect_condition(fp.name)
            if cond is None or cond in seen_conds:
                continue
            seen_conds.add(cond)
            risk_flags = (risky_sessions[sess_idx]
                          if sess_idx < len(risky_sessions) else [])
            phase_pcts = session_aoi_pct_by_phase_risky(str(fp), risk_flags)
            for phase_id, phase_label in PHASES.items():
                aoi_pcts = phase_pcts.get(phase_id, {})
                for aoi_id, aoi_label in FOCUS_AOIS.items():
                    records.append({
                        "Participant": tp_dir.name,
                        "Condition":  cond,
                        "Phase":      phase_label,
                        "AOI":        aoi_label,
                        "Dwell_pct":  aoi_pcts.get(aoi_id, 0.0),
                    })
    return pd.DataFrame(records)


# ── Helpers ───────────────────────────────────────────────────────────────────
def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def complete_subset(df, aoi_label):
    sub = df[df["AOI"] == aoi_label].copy()
    complete_ids = (sub.groupby("Participant")["Condition"]
                    .nunique()
                    .pipe(lambda s: s[s >= 3].index))
    return sub[sub["Participant"].isin(complete_ids)].copy()


def _p_rep(row):
    """Return the reported p and whether GG correction was applied."""
    eps   = float(row.get("eps", 1.0)) if pd.notna(row.get("eps", 1.0)) else 1.0
    p_unc = float(row.get("p_unc", np.nan))
    p_gg  = float(row.get("p_GG_corr", np.nan))
    if eps < 0.999 and not np.isnan(p_gg):
        return p_gg, eps, True
    return p_unc, eps, False


def fmt_anova_row(row):
    source        = str(row["Source"])
    p, eps, gg    = _p_rep(row)
    ng2           = float(row.get("ng2", np.nan))
    corr_note     = " [GG]" if gg else ""
    return (f"  {source:<26s}{corr_note:<7s}"
            f"F({row['ddof1']:.0f},{row['ddof2']:.2f}) = {row['F']:7.3f}  "
            f"p = {p:.4f} {sig_stars(p):<3s}  "
            f"ε = {eps:.3f}  η²p = {ng2:.3f}")


def fmt_posthoc_row(row):
    p_adj = float(row.get("p_corr", row.get("p_unc", np.nan)))
    g     = float(row.get("hedges", np.nan))
    return (f"    {str(row['A']):<12s} vs {str(row['B']):<12s}  "
            f"t({row['dof']:.1f}) = {row['T']:+6.3f}  "
            f"p_Holm = {p_adj:.4f} {sig_stars(p_adj):<3s}  "
            f"Hedges g = {g:+.3f}")


# ── Statistics ────────────────────────────────────────────────────────────────
def run_stats(df, log):
    """
    Run all analyses; write text log; return structured results for table figure.
    """
    n_total = df["Participant"].nunique()
    log.write("=" * 78 + "\n")
    log.write("rmANOVA — AOI DWELL TIME at RISKY intersections (phases 0–2)\n")
    log.write(f"Total participants in dataset: {n_total}\n")
    log.write("Each AOI is a separate DV; no correction applied across AOIs.\n")
    log.write("Within each ANOVA: Holm correction on pairwise follow-ups.\n")
    log.write("rmANOVA uses listwise deletion; descriptives use all available N.\n")
    log.write("=" * 78 + "\n\n")

    # Structured containers for the PNG table
    anova_collected  = []   # one dict per ANOVA row (AOI × effect)
    phase_ph_collected = []  # one dict per phase post-hoc row
    cond_ph_collected  = []  # one dict per condition post-hoc row

    # ── 2-way rmANOVA (Condition × Phase) per AOI ────────────────────────────
    log.write("-" * 78 + "\n")
    log.write("2-way rmANOVA (Condition × Phase) per AOI\n")
    log.write("  GG correction applied where ε < 1. Holm correction on post-hocs.\n")
    log.write("-" * 78 + "\n\n")

    for aoi_id, aoi_label in FOCUS_AOIS.items():
        sub    = complete_subset(df, aoi_label)
        n_comp = sub["Participant"].nunique()
        log.write("-" * 60 + "\n")
        log.write(f"AOI: {aoi_label}   N (listwise complete) = {n_comp} / {n_total}\n")
        log.write("-" * 60 + "\n")

        try:
            aov = pg.rm_anova(data=sub, dv="Dwell_pct",
                              within=["Condition", "Phase"],
                              subject="Participant",
                              correction=True, detailed=True)
            for _, row in aov.iterrows():
                log.write(fmt_anova_row(row) + "\n")
                p, eps, gg = _p_rep(row)
                anova_collected.append({
                    "aoi":       aoi_label,
                    "n_comp":    n_comp,
                    "effect":    str(row["Source"]),
                    "F":         float(row["F"]),
                    "df_num":    float(row["ddof1"]),
                    "df_den":    float(row["ddof2"]),
                    "eps":       eps,
                    "gg":        gg,
                    "p":         p,
                    "ng2":       float(row.get("ng2", np.nan)),
                    "sig":       sig_stars(p),
                })
        except Exception as ex:
            log.write(f"  ANOVA ERROR: {ex}\n")

        log.write("\n")

        # Post-hoc: Condition (averaged over phases)
        log.write("  Post-hoc Condition (Holm, averaged over phases):\n")
        sub_cond = sub.groupby(["Participant", "Condition"],
                               as_index=False)["Dwell_pct"].mean()
        try:
            ph_c = pg.pairwise_tests(data=sub_cond, dv="Dwell_pct",
                                     within="Condition", subject="Participant",
                                     parametric=True, padjust="holm")
            for _, row in ph_c.iterrows():
                log.write(fmt_posthoc_row(row) + "\n")
                cond_ph_collected.append({
                    "aoi":    aoi_label,
                    "A":      str(row["A"]),
                    "B":      str(row["B"]),
                    "t":      float(row["T"]),
                    "df":     float(row["dof"]),
                    "g":      float(row.get("hedges", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig":    sig_stars(float(row.get("p_corr",
                                                      row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            log.write(f"  Post-hoc error: {ex}\n")

        log.write("\n")

        # Post-hoc: Phase (averaged over conditions)
        log.write("  Post-hoc Phase (Holm, averaged over conditions):\n")
        sub_ph = sub.groupby(["Participant", "Phase"],
                             as_index=False)["Dwell_pct"].mean()
        try:
            ph_p = pg.pairwise_tests(data=sub_ph, dv="Dwell_pct",
                                     within="Phase", subject="Participant",
                                     parametric=True, padjust="holm")
            for _, row in ph_p.iterrows():
                log.write(fmt_posthoc_row(row) + "\n")
                phase_ph_collected.append({
                    "aoi":    aoi_label,
                    "A":      str(row["A"]),
                    "B":      str(row["B"]),
                    "t":      float(row["T"]),
                    "df":     float(row["dof"]),
                    "g":      float(row.get("hedges", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig":    sig_stars(float(row.get("p_corr",
                                                      row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            log.write(f"  Post-hoc error: {ex}\n")

        log.write("\n")

    # ── Descriptive statistics ────────────────────────────────────────────────
    log.write("\n" + "-" * 78 + "\n")
    log.write("Descriptive statistics (mean ± SD, all available N)\n")
    log.write("-" * 78 + "\n\n")
    for aoi_label in FOCUS_AOIS.values():
        log.write(f"  AOI: {aoi_label}\n")
        sub = df[df["AOI"] == aoi_label]
        tbl = sub.groupby(["Condition", "Phase"])["Dwell_pct"].agg(
            Mean="mean", SD="std", N="count").reset_index()
        for _, r in tbl.iterrows():
            log.write(f"    {r['Condition']:<12s}  {r['Phase']:<16s}  "
                      f"M = {r['Mean']:6.2f}%   SD = {r['SD']:5.2f}   N = {int(r['N'])}\n")
        log.write("\n")

    return anova_collected, phase_ph_collected, cond_ph_collected


# ── PNG table figure ──────────────────────────────────────────────────────────
def make_table_figure(anova_collected, phase_ph_collected, cond_ph_collected,
                      out_path):
    """
    Two stacked tables:
      Top   — 2-way rmANOVA results (one row per AOI × effect)
      Bottom — Post-hoc phase contrasts  +  condition contrasts
    """
    HDR_COLOR  = "#2c5f8a"
    HDR_FG     = "white"
    SUB_COLOR  = "#4a4a4a"   # subheader rows
    SUB_FG     = "white"

    def _cell_bg(aoi, sig):
        base = AOI_COLORS.get(aoi, "#f5f5f5")
        return base

    # ── Build ANOVA table data ─────────────────────────────────────────────
    anova_cols  = ["AOI (N)", "Effect", "F", "df", "ε", "p", "η²p", ""]
    anova_data  = []
    anova_bgs   = []

    prev_aoi = None
    for r in anova_collected:
        aoi_cell = f"{r['aoi']} (N={r['n_comp']})" if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        gg_mark  = "†" if r["gg"] else ""
        p_str    = f"{r['p']:.4f}{gg_mark}"
        ng2_str  = f"{r['ng2']:.3f}" if not np.isnan(r["ng2"]) else "—"
        anova_data.append([
            aoi_cell,
            r["effect"],
            f"{r['F']:.3f}",
            f"({r['df_num']:.0f}, {r['df_den']:.1f})",
            f"{r['eps']:.3f}",
            p_str,
            ng2_str,
            r["sig"],
        ])
        bg = _cell_bg(r["aoi"], r["sig"])
        anova_bgs.append([bg] * len(anova_cols))

    # ── Build post-hoc table data ──────────────────────────────────────────
    ph_cols = ["AOI", "Factor", "Contrast", "t", "df", "Hedges g", "p (Holm)", ""]
    ph_data = []
    ph_bgs  = []

    prev_aoi = None
    for r in phase_ph_collected:
        aoi_cell = r["aoi"] if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        contrast = f"{r['A']}  vs  {r['B']}"
        g_str    = f"{r['g']:+.3f}" if not np.isnan(r["g"]) else "—"
        ph_data.append([
            aoi_cell, "Phase", contrast,
            f"{r['t']:+.3f}", f"{r['df']:.0f}",
            g_str, f"{r['p_holm']:.4f}", r["sig"],
        ])
        ph_bgs.append([_cell_bg(r["aoi"], r["sig"])] * len(ph_cols))

    prev_aoi = None
    for r in cond_ph_collected:
        aoi_cell = r["aoi"] if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        contrast = f"{r['A']}  vs  {r['B']}"
        g_str    = f"{r['g']:+.3f}" if not np.isnan(r["g"]) else "—"
        ph_data.append([
            aoi_cell, "Condition", contrast,
            f"{r['t']:+.3f}", f"{r['df']:.0f}",
            g_str, f"{r['p_holm']:.4f}", r["sig"],
        ])
        ph_bgs.append([_cell_bg(r["aoi"], r["sig"])] * len(ph_cols))

    # ── Draw figure ────────────────────────────────────────────────────────
    n_anova = len(anova_data)
    n_ph    = len(ph_data)
    row_h   = 0.38   # inches per row
    hdr_h   = 0.5

    total_h = (n_anova + 1) * row_h + hdr_h + (n_ph + 1) * row_h + hdr_h + 1.8
    fig = plt.figure(figsize=(14, total_h))

    # ── Section title helper ───────────────────────────────────────────────
    def add_section(ax_rect, title, col_labels, cell_data, cell_bgs, col_widths):
        ax = fig.add_axes(ax_rect)
        ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="bold",
                     loc="left", pad=6, color="#222222")

        tbl = ax.table(
            cellText=cell_data,
            colLabels=col_labels,
            cellColours=cell_bgs,
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)

        # Style header
        for j in range(len(col_labels)):
            cell = tbl[(0, j)]
            cell.set_facecolor(HDR_COLOR)
            cell.set_text_props(color=HDR_FG, fontweight="bold")

        # Style data rows: bold significant p cells (col index 6 = p)
        for i in range(1, len(cell_data) + 1):
            for j in range(len(col_labels)):
                cell = tbl[(i, j)]
                cell.set_edgecolor("#cccccc")
                cell.set_linewidth(0.5)
            # Bold the sig column
            sig_val = cell_data[i - 1][-1]
            if sig_val not in ("ns", ""):
                tbl[(i, len(col_labels) - 1)].set_text_props(
                    fontweight="bold", color="#aa0000")

        # Column widths (relative)
        for j, w in enumerate(col_widths):
            for i in range(len(cell_data) + 1):
                tbl[(i, j)].set_width(w)

        tbl.scale(1, 1.55)
        return ax

    # Compute y positions (axes fractions, bottom up)
    margin_b = 0.05
    gap      = 0.06
    note_h   = 0.04

    ph_frac   = (n_ph + 1) * row_h / total_h
    anova_frac = (n_anova + 1) * row_h / total_h
    hdr_frac  = hdr_h / total_h

    # Post-hoc table (bottom)
    ph_bottom   = margin_b + note_h
    ph_rect     = [0.01, ph_bottom, 0.98, ph_frac + hdr_frac * 0.6]

    # ANOVA table (top)
    anova_bottom = ph_bottom + ph_frac + hdr_frac * 0.6 + gap
    anova_rect   = [0.01, anova_bottom, 0.98, anova_frac + hdr_frac * 0.6]

    anova_col_w = [0.14, 0.18, 0.08, 0.12, 0.06, 0.10, 0.07, 0.05]
    ph_col_w    = [0.09, 0.09, 0.22, 0.08, 0.06, 0.10, 0.10, 0.06]

    add_section(
        anova_rect,
        "2-way rmANOVA: Condition × Phase (per AOI, separate DVs, no cross-AOI correction)",
        anova_cols, anova_data, anova_bgs, anova_col_w,
    )
    add_section(
        ph_rect,
        "Post-hoc pairwise contrasts (Holm-corrected within each ANOVA, averaged over the other factor)",
        ph_cols, ph_data, ph_bgs, ph_col_w,
    )

    # Footnote
    note = ("† GG-corrected p reported where ε < 1.  "
            "Hedges g computed on condition- or phase-averaged values.  "
            "Row colours: LEFT / CENTER / RIGHT")
    fig.text(0.01, margin_b * 0.4, note, fontsize=7.5, color="#555555", va="bottom")

    fig.suptitle(
        "rmANOVA — AOI Dwell Time at RISKY Intersections (phase 3 excluded)",
        fontsize=12, fontweight="bold", y=0.995
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Bar-chart summary figure ──────────────────────────────────────────────────
def make_summary_figure(df, cond_ph_collected, out_path):
    """3 rows (AOI) × 3 cols (Phase): mean ± CI bars per condition."""
    phase_order = list(PHASES.values())
    aoi_labels  = list(FOCUS_AOIS.values())

    fig, axes = plt.subplots(len(aoi_labels), len(phase_order),
                             figsize=(len(phase_order) * 5.5, len(aoi_labels) * 4.0),
                             sharey="row")

    bar_w   = 0.22
    spacing = bar_w * 1.1
    n_cond  = len(COND_ORDER)
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    rng     = np.random.default_rng(42)

    # Build lookup for significant condition pairs per AOI
    sig_cond_pairs = {}   # aoi_label → list of (A, B)
    for r in cond_ph_collected:
        if r["sig"] not in ("ns", ""):
            sig_cond_pairs.setdefault(r["aoi"], []).append((r["A"], r["B"]))

    for row_i, aoi_label in enumerate(aoi_labels):
        sub_aoi = df[df["AOI"] == aoi_label]
        for col_i, phase_label in enumerate(phase_order):
            ax  = axes[row_i][col_i]
            sub = sub_aoi[sub_aoi["Phase"] == phase_label]

            for ci, cond in enumerate(COND_ORDER):
                vals = sub[sub["Condition"] == cond]["Dwell_pct"].values
                m    = np.mean(vals) if len(vals) else 0.0
                ci95 = (1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals))
                        if len(vals) > 1 else 0.0)
                xc = offsets[ci]

                ax.bar(xc, m, width=bar_w,
                       color=COND_COLORS[cond], edgecolor="white",
                       linewidth=0.5, zorder=3,
                       label=f"{cond} (N={len(vals)})"
                       if row_i == 0 and col_i == 0 else "")
                ax.errorbar(xc, m, yerr=ci95, fmt="none",
                            ecolor="black", elinewidth=1.1,
                            capsize=3, capthick=1.1, zorder=4)
                jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
                ax.scatter(xc + jitter, vals, s=18, color=COND_COLORS[cond],
                           edgecolors="white", linewidths=0.4,
                           alpha=0.75, zorder=5)

            ax.set_xlim(-(n_cond) * spacing, (n_cond) * spacing)
            ax.set_xticks(offsets)
            ax.set_xticklabels(COND_ORDER, fontsize=8, rotation=20, ha="right")
            ax.set_ylim(0, None)
            ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
            ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
            ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
            ax.set_facecolor("#f9f9f9")

            if col_i == 0:
                ax.set_ylabel(f"{aoi_label}\nDwell %", fontsize=9, fontweight="bold")
            if row_i == 0:
                ax.set_title(phase_label, fontsize=11, fontweight="bold", pad=5)

            # Annotate significant condition pairs
            pairs_for_aoi = sig_cond_pairs.get(aoi_label, [])
            if pairs_for_aoi:
                cond_x = {c: offsets[i] for i, c in enumerate(COND_ORDER)}
                y_max  = ax.get_ylim()[1]
                step   = y_max * 0.12
                y_br   = y_max * 1.02
                for (A, B) in pairs_for_aoi:
                    ax.annotate("", xy=(cond_x[B], y_br), xytext=(cond_x[A], y_br),
                                arrowprops=dict(arrowstyle="-", color="#333333", lw=1.2))
                    r_match = next((r for r in cond_ph_collected
                                    if r["aoi"] == aoi_label
                                    and ((r["A"] == A and r["B"] == B)
                                         or (r["A"] == B and r["B"] == A))), None)
                    label = r_match["sig"] if r_match else "*"
                    ax.text((cond_x[A] + cond_x[B]) / 2, y_br + step * 0.15,
                            label, ha="center", va="bottom", fontsize=9,
                            color="#cc0000", fontweight="bold")
                    y_br += step * 0.6
                ax.set_ylim(0, y_br + step * 0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=n_cond,
               fontsize=9, framealpha=0.95, bbox_to_anchor=(0.5, -0.02),
               title="Condition", title_fontsize=9)

    fig.suptitle(
        "AOI dwell time at RISKY intersections — by condition and phase\n"
        f"Bars = mean  |  error bars = 95% CI  |  dots = participants  |  "
        f"brackets = significant Holm-corrected condition differences",
        fontsize=10, y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    tp_dirs = sorted(
        [d for d in Path(SIMP_DIR).iterdir()
         if d.is_dir() and d.name.startswith("TP")],
        key=lambda d: _nat_key(d.name)
    )

    print("Extracting data...")
    df = build_dataframe(tp_dirs)
    print(f"  {df['Participant'].nunique()} participants, "
          f"{len(df)} rows (participant × condition × phase × AOI)")

    csv_path = os.path.join(SIMP_DIR, "STATS_rmanova_risky_aoi.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Data saved: {csv_path}")

    txt_path = os.path.join(SIMP_DIR, "STATS_rmanova_risky_aoi.txt")
    log_buf  = io.StringIO()

    print("\nRunning statistics...")
    anova_collected, phase_ph_collected, cond_ph_collected = run_stats(df, log_buf)

    output = log_buf.getvalue()
    print(output)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(output)
    print(f"Results saved: {txt_path}")

    print("\nGenerating PNG table...")
    make_table_figure(
        anova_collected, phase_ph_collected, cond_ph_collected,
        os.path.join(SIMP_DIR, "STATS_rmanova_table.png"),
    )

    print("Generating summary bar-chart figure...")
    make_summary_figure(
        df, cond_ph_collected,
        os.path.join(SIMP_DIR, "STATS_rmanova_summary.png"),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
