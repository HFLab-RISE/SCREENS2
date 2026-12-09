"""
plot_aoi_dwell_group_by_phase_risky_onroad.py

Same as plot_aoi_dwell_group_by_phase_risky_only.py but combines
LEFT + CENTER + RIGHT + L.MIR + R.MIR into a single "On road" bar.

Remaining bars: On road · DD · CID · No AOI

The "On road" value per participant is the sum of dwell-time percentages
for those five AOIs (same phase-time denominator, so summing % is valid).

Output:
    TP data/Simplified/GROUP_aoi_dwell_by_phase_risky_onroad.png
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
import matplotlib.ticker
from pathlib import Path
import pandas as pd
import pingouin as pg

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

PHASES = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}

# AOIs combined into "On road"
ON_ROAD_AOIS = [1, 2, 3, 6, 7]   # CENTER, LEFT, RIGHT, L.MIR, R.MIR
ON_ROAD_KEY  = "on_road"

# Output AOI order (using raw AOI indices + sentinel key for On road)
NEW_AOI_ORDER = [ON_ROAD_KEY, 4, 5, -1]
NEW_AOI_LABEL = {
    ON_ROAD_KEY: "On road\n(L+C+R+mirrors)",
    4:           "DD",
    5:           "CID",
    -1:          "No AOI",
}

# All individual AOIs still needed at collection time
ALL_AOIS = [1, 2, 3, 4, 5, 6, 7, -1]

GROUP_EXCLUDE = {"TP5", "TP8"}   # excluded from group analysis

COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

# ── Segment helpers ────────────────────────────────────────────────────────────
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
    """Returns {phase_id: {aoi: pct_of_phase_time}} for all individual AOIs."""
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
        for target in ALL_AOIS:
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


# ── Data collection ────────────────────────────────────────────────────────────
def collect_group_data(tp_dirs):
    """
    Returns (values, tp_names).
    values : {phase_id: {cond: {aoi_key: [per-participant values]}}}
    aoi_key is ON_ROAD_KEY ("on_road"), 4, 5, or -1.

    On-road value per participant = sum of pct for AOIs in ON_ROAD_AOIS.
    NaN if the entire phase is missing for that participant.
    """
    values = {
        ph: {c: {a: [] for a in NEW_AOI_ORDER} for c in COND_ORDER}
        for ph in PHASES
    }
    tp_names = []

    for tp_dir in tp_dirs:
        if tp_dir.name in GROUP_EXCLUDE:
            continue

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
                if phase_entry is None:
                    # Whole phase missing → NaN for all output keys
                    for key in NEW_AOI_ORDER:
                        values[phase_id][cond][key].append(np.nan)
                else:
                    # On road = sum of pct for the 5 combined AOIs (0.0 if absent)
                    on_road = sum(phase_entry.get(a, 0.0) for a in ON_ROAD_AOIS)
                    values[phase_id][cond][ON_ROAD_KEY].append(on_road)
                    # Remaining individual AOIs
                    for key in [4, 5, -1]:
                        values[phase_id][cond][key].append(phase_entry.get(key, 0.0))

    return values, tp_names


# ── Statistics helpers (identical approach to plot_aoi_phase_contrasts_risky) ─
from statsmodels.stats.multitest import multipletests


def cond_paired_ttest(a1, a2):
    """
    Paired t-test with pairwise NaN deletion.
    Returns (t, p, dz, n)  where dz = Cohen's dz (mean_diff / SD_diff).
    """
    a1, a2 = np.array(a1, float), np.array(a2, float)
    ok = ~(np.isnan(a1) | np.isnan(a2))
    n  = int(ok.sum())
    if n < 3:
        return np.nan, np.nan, np.nan, n
    diff = a1[ok] - a2[ok]
    t, p = stats.ttest_rel(a1[ok], a2[ok])
    dz   = float(np.mean(diff) / np.std(diff, ddof=1))
    return float(t), float(p), dz, n


def holm_adjust(p_values):
    """Holm step-down correction; NaN inputs passed through."""
    arr   = np.array(p_values, dtype=float)
    valid = ~np.isnan(arr)
    if valid.sum() == 0:
        return arr.copy()
    _, p_adj_valid, _, _ = multipletests(arr[valid], alpha=0.05, method="holm")
    result = arr.copy()
    result[valid] = p_adj_valid
    return result


def stars(p):
    if np.isnan(p): return "—"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return "n.s."


def draw_bracket(ax, x1, x2, y, label, tick_h, col="black", fs=7.5):
    ax.plot([x1, x1, x2, x2],
            [y - tick_h, y, y, y - tick_h],
            lw=0.9, color=col, clip_on=False, zorder=8)
    is_sig = label not in ("n.s.", "—")
    ax.text((x1 + x2) / 2, y + tick_h * 0.3, label,
            ha="center", va="bottom", fontsize=fs, clip_on=False, zorder=8,
            color=col if is_sig else "#666666",
            fontweight="bold" if is_sig else "normal")


# ── Stat table PNG (rmANOVA format, matching STATS_rmanova_table.png) ─────────
def save_stat_table(values, tp_names, out_dir):
    """
    2-way rmANOVA (Condition × Phase) per AOI group + Holm-corrected post-hocs.
    Two-section PNG table matching the format of STATS_rmanova_table.png.
    Output: GROUP_aoi_dwell_by_phase_risky_onroad_stattable.png
    """
    KEY_TO_LABEL = {ON_ROAD_KEY: "On road", 4: "DD", 5: "CID", -1: "No AOI"}
    AOI_TABLE_COLORS = {
        "On road": "#dce8fb",
        "DD":      "#fef3cd",
        "CID":     "#ffe8cc",
        "No AOI":  "#f0f0f0",
    }
    HDR_COLOR = "#2c5f8a"
    HDR_FG    = "white"
    n_total   = len(tp_names)

    # ── Build long-format DataFrame ──────────────────────────────────────────
    records = []
    for i, tp in enumerate(tp_names):
        for phase_id, phase_label in PHASES.items():
            for key in NEW_AOI_ORDER:
                for cond in COND_ORDER:
                    records.append({
                        "Participant": tp,
                        "Condition":  cond,
                        "Phase":      phase_label,
                        "AOI":        KEY_TO_LABEL[key],
                        "Dwell_pct":  float(values[phase_id][cond][key][i]),
                    })
    df = pd.DataFrame(records)

    # ── Helpers ──────────────────────────────────────────────────────────────
    def p_rep(row):
        eps   = float(row.get("eps", 1.0)) if pd.notna(row.get("eps", 1.0)) else 1.0
        p_unc = float(row.get("p_unc", np.nan))
        p_gg  = float(row.get("p_GG_corr", np.nan))
        if eps < 0.999 and not np.isnan(p_gg):
            return p_gg, eps, True
        return p_unc, eps, False

    def sig_s(p):
        if pd.isna(p): return "—"
        if p < 0.001:  return "***"
        if p < 0.01:   return "**"
        if p < 0.05:   return "*"
        return "ns"

    # ── Run rmANOVA + post-hocs per AOI ─────────────────────────────────────
    aoi_labels         = [KEY_TO_LABEL[k] for k in NEW_AOI_ORDER]
    anova_collected    = []
    phase_ph_collected = []
    cond_ph_collected  = []

    for aoi_label in aoi_labels:
        sub = df[(df["AOI"] == aoi_label) & df["Dwell_pct"].notna()].copy()

        # Listwise complete: participant needs all 9 cells (3 cond × 3 phase)
        pivot = sub.pivot_table(
            index="Participant", columns=["Condition", "Phase"],
            values="Dwell_pct", aggfunc="mean")
        complete_ids = pivot.dropna().index
        sub_c  = sub[sub["Participant"].isin(complete_ids)].copy()
        n_comp = int(sub_c["Participant"].nunique())
        print(f"  {aoi_label}: n_comp={n_comp}/{n_total}")

        effects = ["Condition", "Phase", "Condition * Phase"]
        if n_comp >= 3:
            try:
                aov = pg.rm_anova(data=sub_c, dv="Dwell_pct",
                                  within=["Condition", "Phase"],
                                  subject="Participant",
                                  correction=True, detailed=True)
                for _, row in aov.iterrows():
                    p, eps, gg = p_rep(row)
                    anova_collected.append({
                        "aoi": aoi_label, "n_comp": n_comp,
                        "effect": str(row["Source"]),
                        "F": float(row["F"]),
                        "df_num": float(row["ddof1"]),
                        "df_den": float(row["ddof2"]),
                        "eps": eps, "gg": gg, "p": p,
                        "ng2": float(row.get("ng2", np.nan)),
                        "sig": sig_s(p),
                    })
            except Exception as ex:
                print(f"    ANOVA failed ({aoi_label}): {ex}")
                for eff in effects:
                    anova_collected.append({
                        "aoi": aoi_label, "n_comp": n_comp, "effect": eff,
                        "F": np.nan, "df_num": np.nan, "df_den": np.nan,
                        "eps": np.nan, "gg": False, "p": np.nan,
                        "ng2": np.nan, "sig": "—",
                    })
        else:
            print(f"    Skipping ANOVA (n_comp < 3)")
            for eff in effects:
                anova_collected.append({
                    "aoi": aoi_label, "n_comp": n_comp, "effect": eff,
                    "F": np.nan, "df_num": np.nan, "df_den": np.nan,
                    "eps": np.nan, "gg": False, "p": np.nan,
                    "ng2": np.nan, "sig": "—",
                })

        if n_comp < 3:
            continue

        # Post-hoc Phase (averaged over conditions)
        sub_ph = (sub_c.groupby(["Participant", "Phase"], as_index=False)
                       ["Dwell_pct"].mean())
        try:
            ph_p = pg.pairwise_tests(
                data=sub_ph, dv="Dwell_pct", within="Phase",
                subject="Participant", parametric=True, padjust="holm")
            for _, row in ph_p.iterrows():
                phase_ph_collected.append({
                    "aoi": aoi_label,
                    "A": str(row["A"]), "B": str(row["B"]),
                    "t": float(row["T"]), "df": float(row["dof"]),
                    "g": float(row.get("hedges", np.nan)),
                    "p_unc":  float(row.get("p_unc", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig": sig_s(float(row.get("p_corr", row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            print(f"    Phase post-hoc failed ({aoi_label}): {ex}")

        # Post-hoc Condition (averaged over phases)
        sub_cnd = (sub_c.groupby(["Participant", "Condition"], as_index=False)
                        ["Dwell_pct"].mean())
        try:
            ph_c = pg.pairwise_tests(
                data=sub_cnd, dv="Dwell_pct", within="Condition",
                subject="Participant", parametric=True, padjust="holm")
            for _, row in ph_c.iterrows():
                cond_ph_collected.append({
                    "aoi": aoi_label,
                    "A": str(row["A"]), "B": str(row["B"]),
                    "t": float(row["T"]), "df": float(row["dof"]),
                    "g": float(row.get("hedges", np.nan)),
                    "p_unc":  float(row.get("p_unc", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig": sig_s(float(row.get("p_corr", row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            print(f"    Condition post-hoc failed ({aoi_label}): {ex}")

    # ── Build table cell data ────────────────────────────────────────────────
    anova_cols = ["AOI", "Effect", "F", "df", "ε", "η²p", "p (GG-corr\nwhere ε<1)", ""]
    anova_data, anova_bgs = [], []
    prev_aoi = None
    for r in anova_collected:
        aoi_cell = r["aoi"] if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        F_s   = f"{r['F']:.3f}"  if not np.isnan(r["F"])    else "—"
        df_s  = (f"({r['df_num']:.0f}, {r['df_den']:.1f})"
                 if not np.isnan(r["df_num"]) else "—")
        eps_s = f"{r['eps']:.3f}" if not np.isnan(r["eps"]) else "—"
        p_s   = f"{r['p']:.4f}" if not np.isnan(r["p"]) else "—"
        ng2_s = f"{r['ng2']:.3f}" if not np.isnan(r["ng2"]) else "—"
        anova_data.append([aoi_cell, r["effect"], F_s, df_s,
                           eps_s, ng2_s, p_s, r["sig"]])
        anova_bgs.append([AOI_TABLE_COLORS.get(r["aoi"], "#f5f5f5")] * len(anova_cols))

    ph_cols = ["AOI", "Factor", "Contrast", "t", "df", "Hedges g", "p (uncorr)", "p (Holm)", ""]
    ph_data, ph_bgs = [], []
    prev_aoi = None
    for r in cond_ph_collected:
        aoi_cell = r["aoi"] if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        g_s     = f"{r['g']:+.3f}"      if not np.isnan(r["g"])     else "—"
        p_unc_s = f"{r['p_unc']:.4f}"   if not np.isnan(r["p_unc"]) else "—"
        ph_data.append([aoi_cell, "Condition", f"{r['A']}  vs  {r['B']}",
                        f"{r['t']:+.3f}", f"{r['df']:.0f}",
                        g_s, p_unc_s, f"{r['p_holm']:.4f}", r["sig"]])
        ph_bgs.append([AOI_TABLE_COLORS.get(r["aoi"], "#f5f5f5")] * len(ph_cols))

    prev_aoi = None
    for r in phase_ph_collected:
        aoi_cell = r["aoi"] if r["aoi"] != prev_aoi else ""
        prev_aoi = r["aoi"]
        g_s     = f"{r['g']:+.3f}"      if not np.isnan(r["g"])     else "—"
        p_unc_s = f"{r['p_unc']:.4f}"   if not np.isnan(r["p_unc"]) else "—"
        ph_data.append([aoi_cell, "Phase", f"{r['A']}  vs  {r['B']}",
                        f"{r['t']:+.3f}", f"{r['df']:.0f}",
                        g_s, p_unc_s, f"{r['p_holm']:.4f}", r["sig"]])
        ph_bgs.append([AOI_TABLE_COLORS.get(r["aoi"], "#f5f5f5")] * len(ph_cols))

    # ── Render figure ────────────────────────────────────────────────────────
    n_anova  = len(anova_data)
    n_ph     = len(ph_data)
    row_h    = 0.38
    hdr_h    = 0.50
    total_h  = (n_anova + 1)*row_h + hdr_h + (n_ph + 1)*row_h + hdr_h + 0.60
    fig      = plt.figure(figsize=(14, total_h))

    def add_section(ax_rect, title, col_labels, cell_data, cell_bgs, col_widths):
        ax = fig.add_axes(ax_rect)
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=10, fontweight="bold",
                         loc="left", pad=6, color="#222222")
        # bbox=[0,0,1,1] fills the axes exactly — no overflow, no centering gaps
        tbl = ax.table(cellText=cell_data, colLabels=col_labels,
                       cellColours=cell_bgs, cellLoc="center",
                       bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        for j in range(len(col_labels)):
            tbl[(0, j)].set_facecolor(HDR_COLOR)
            tbl[(0, j)].set_text_props(color=HDR_FG, fontweight="bold")
        for i in range(1, len(cell_data) + 1):
            for j in range(len(col_labels)):
                tbl[(i, j)].set_edgecolor("#cccccc")
                tbl[(i, j)].set_linewidth(0.5)
            if cell_data[i - 1][-1] not in ("ns", "—", ""):
                tbl[(i, len(col_labels) - 1)].set_text_props(
                    fontweight="bold", color="#aa0000")
        for j, w in enumerate(col_widths):
            for i in range(len(cell_data) + 1):
                tbl[(i, j)].set_width(w)
        return tbl

    margin_b   = 0.01
    gap        = 0.030          # tight gap — just room for the inter-table title
    ph_frac    = (n_ph + 1)    * row_h / total_h
    anova_frac = (n_anova + 1) * row_h / total_h
    hdr_frac   = hdr_h / total_h

    ph_top     = margin_b + ph_frac + hdr_frac * 0.6
    anova_bot  = ph_top + gap
    anova_top  = anova_bot + anova_frac + hdr_frac * 0.6

    ph_rect    = [0.01, margin_b, 0.98, ph_frac + hdr_frac * 0.6]
    anova_rect = [0.01, anova_bot, 0.98, anova_frac + hdr_frac * 0.6]

    # Post-hoc section title — centred vertically in the gap
    fig.text(0.02, ph_top + gap * 0.5,
             "Post-hoc pairwise contrasts (Holm-corrected within each ANOVA)",
             fontsize=12, fontweight="bold", va="center", color="#222222")

    anova_tbl = add_section(
                anova_rect, "",
                anova_cols, anova_data, anova_bgs,
                [0.14, 0.18, 0.08, 0.12, 0.06, 0.07, 0.13, 0.05])

    # Colour η²p cells: medium ≥0.06 → green, large ≥0.14 → bold green
    ETA_COL = anova_cols.index("η²p")
    for i, row in enumerate(anova_data):
        try:
            eta_val = float(row[ETA_COL])
        except (ValueError, TypeError):
            continue
        if eta_val >= 0.14:
            anova_tbl[(i + 1, ETA_COL)].set_text_props(color="#1b5e20", fontweight="bold")
        elif eta_val >= 0.06:
            anova_tbl[(i + 1, ETA_COL)].set_text_props(color="#2e7d32")

    ph_tbl = add_section(
                ph_rect, "",
                ph_cols, ph_data, ph_bgs,
                [0.09, 0.09, 0.20, 0.07, 0.05, 0.09, 0.09, 0.09, 0.05])

    # Colour Hedges g cells: medium |g|≥0.5 → green, large |g|≥0.8 → bold green
    G_COL = ph_cols.index("Hedges g")
    for i, row in enumerate(ph_data):
        try:
            g_val = float(row[G_COL])
        except (ValueError, TypeError):
            continue
        if abs(g_val) >= 0.8:
            ph_tbl[(i + 1, G_COL)].set_text_props(color="#1b5e20", fontweight="bold")
        elif abs(g_val) >= 0.5:
            ph_tbl[(i + 1, G_COL)].set_text_props(color="#2e7d32")

    # Position suptitle just above the ANOVA table (dynamically derived)
    suptitle_y = min(anova_top + 0.016, 0.998)
    fig.suptitle(
        f"rmANOVA — AOI Dwell Time at RISKY Intersections  "
        f"(N={n_total}, phase 3 excluded, TP5 & TP8 excluded)",
        fontsize=12, fontweight="bold", y=suptitle_y,
    )

    out_path = os.path.join(out_dir,
        "GROUP_aoi_dwell_by_phase_risky_onroad_stattable.png")
    os.makedirs(out_dir, exist_ok=True)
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

    print("Collecting data (risky segments only, by phase, phase 3 excluded)...")
    values, tp_names = collect_group_data(tp_dirs)
    n_total = len(tp_names)
    print(f"Participants: {n_total}  ({', '.join(tp_names)})")

    # Pre-compute data ceiling BEFORE drawing so we can set ylim inside the loop
    data_ceil = 0.0
    for ph_id in PHASES:
        for cond in COND_ORDER:
            for key in NEW_AOI_ORDER:
                vals = [v for v in values[ph_id][cond][key] if not np.isnan(v)]
                if vals:
                    data_ceil = max(data_ceil, max(vals))
    data_ceil   = max(data_ceil, 1.0)
    y_top_data  = data_ceil * 1.18   # used per-axis; updated after loop if sig brackets exist
    print(f"data_ceil={data_ceil:.1f}  y_top_data={y_top_data:.1f}")

    n_phases = len(PHASES)
    n_aoi    = len(NEW_AOI_ORDER)
    n_cond   = len(COND_ORDER)

    fig, axes = plt.subplots(1, n_phases,
                             figsize=(n_phases * 5.5, 6.5),
                             sharey=True)

    bar_w   = 0.24
    spacing = bar_w * 1.12
    offsets = np.array([-(n_cond - 1) / 2 + i for i in range(n_cond)]) * spacing
    x       = np.arange(n_aoi, dtype=float)
    rng     = np.random.default_rng(42)

    # Condition pairs and their labels (matching column order in stat table)
    COND_PAIRS       = [(0, 1), (0, 2), (1, 2)]   # BL-CB, BL-CA, CB-CA
    COND_PAIR_LABELS = ["BL vs CB", "BL vs CA", "CB vs CA"]
    # Bracket level: adjacent pairs at level 0, spanning at level 1
    PAIR_LEVEL = {(0, 1): 0, (1, 2): 0, (0, 2): 1}

    # Console header
    print(f"\n{'Phase':<15} {'AOI':<24}  "
          f"{'t':>7} {'p_raw':>7} {'p_adj':>7} {'dz':>6} {'n':>3}  sig")
    print("-" * 78)

    all_results  = []   # for stat table
    global_y_top = 0.0

    for ax, (phase_id, phase_label) in zip(axes, PHASES.items()):

        # Pre-compute per-condition means / CIs / valid lists
        cond_valid = {}
        cond_means = {}
        cond_cis   = {}
        cond_xc    = {}

        for ci, cond in enumerate(COND_ORDER):
            v_list = values[phase_id][cond]
            vd     = {k: [v for v in v_list[k] if not np.isnan(v)]
                      for k in NEW_AOI_ORDER}
            ns    = np.array([len(vd[k]) for k in NEW_AOI_ORDER])
            means = np.array([np.mean(vd[k]) if vd[k] else 0.0
                              for k in NEW_AOI_ORDER])
            cis   = np.array([
                stats.t.ppf(0.975, df=ns[ki] - 1)
                * np.std(vd[k], ddof=1) / np.sqrt(ns[ki])
                if ns[ki] >= 3 else np.nan
                for ki, k in enumerate(NEW_AOI_ORDER)
            ])
            cond_valid[cond] = vd
            cond_means[cond] = means
            cond_cis[cond]   = cis
            cond_xc[cond]    = x + offsets[ci]

        # ── Draw bars, CIs, mean labels, dots ─────────────────────────────────
        for ci, cond in enumerate(COND_ORDER):
            means = cond_means[cond]
            cis   = cond_cis[cond]
            xc    = cond_xc[cond]

            ax.bar(xc, means, width=bar_w, color=COND_COLORS[cond],
                   edgecolor="white", linewidth=0.5,
                   label=f"{cond} (N={n_total})", zorder=3)
            ax.errorbar(xc, means, yerr=cis, fmt="none", ecolor="#666666",
                        elinewidth=1.0, capsize=3, capthick=1.0, zorder=4)

            for ki in range(n_aoi):
                if means[ki] > 0:
                    ax.text(xc[ki], means[ki], f"{means[ki]:.1f}",
                            ha="center", va="bottom", fontsize=6.0,
                            fontweight="bold", color="black", zorder=6,
                            clip_on=True)

            for ki, key in enumerate(NEW_AOI_ORDER):
                vals = cond_valid[cond][key]
                if not vals:
                    continue
                jitter = rng.uniform(-bar_w * 0.32, bar_w * 0.32, size=len(vals))
                ax.scatter(xc[ki] + jitter, vals, s=18, color=COND_COLORS[cond],
                           edgecolors="white", linewidths=0.4, alpha=0.7, zorder=5)

        # ── Condition contrasts + brackets per AOI group ───────────────────────
        for ki, key in enumerate(NEW_AOI_ORDER):
            aoi_label = NEW_AOI_LABEL[key].replace("\n", " ")

            # Full arrays (with NaN) per condition
            arrays = [np.array(values[phase_id][cond][key], float)
                      for cond in COND_ORDER]

            # Pairwise paired t-tests, Holm correction (k=3 per group)
            raw_stats_list = [cond_paired_ttest(arrays[i], arrays[j])
                              for (i, j) in COND_PAIRS]
            raw_ps  = [rs[1] for rs in raw_stats_list]
            adj_ps  = holm_adjust(raw_ps)

            # Console + collect for stat table
            for idx, (i, j) in enumerate(COND_PAIRS):
                t_v, p_raw, dz_v, n_v = raw_stats_list[idx]
                p_adj = adj_ps[idx]
                lbl   = COND_PAIR_LABELS[idx]
                t_s   = f"{t_v:+.3f}" if not np.isnan(t_v) else "    n/a"
                pr_s  = f"{p_raw:.4f}" if not np.isnan(p_raw) else "   n/a"
                pa_s  = f"{p_adj:.4f}" if not np.isnan(p_adj) else "   n/a"
                dz_s  = f"{dz_v:+.3f}" if not np.isnan(dz_v) else "    n/a"
                print(f"{phase_label:<15} {aoi_label:<14} {lbl:<10} "
                      f"{t_s:>7} {pr_s:>7} {pa_s:>7} {dz_s:>6} {n_v:>3}  "
                      f"{stars(p_adj)}")
                all_results.append(dict(
                    phase=phase_label, aoi=aoi_label, pair=lbl,
                    t=t_v, p_raw=p_raw, p_adj=p_adj, dz=dz_v, n=n_v,
                ))

            # Local ceiling for bracket placement
            local_max = 0.0
            for cond in COND_ORDER:
                ci_val = cond_cis[cond][ki]
                top    = cond_means[cond][ki] + (ci_val if not np.isnan(ci_val) else 0)
                local_max = max(local_max, top)
                vals = cond_valid[cond][key]
                if vals:
                    local_max = max(local_max, max(vals))
            if local_max < 1.0:
                local_max = 1.0

            tick_h   = max(local_max * 0.040, 0.4)
            y_step   = max(local_max * 0.13,  1.0)
            base_y   = local_max + tick_h

            for idx, (i, j) in enumerate(COND_PAIRS):
                lvl = PAIR_LEVEL[(i, j)]
                y   = base_y + lvl * y_step
                x1  = cond_xc[COND_ORDER[i]][ki]
                x2  = cond_xc[COND_ORDER[j]][ki]
                p_adj = adj_ps[idx]
                if np.isnan(p_adj):
                    continue
                draw_bracket(ax, x1, x2, y, stars(p_adj), tick_h, col="black")
                global_y_top = max(global_y_top, y + tick_h * 2.5)

            print()

        # ── Cosmetics ─────────────────────────────────────────────────────────
        ax.axvline(0.5, color="#bbbbbb", lw=1.0, ls="--", zorder=1)
        ax.set_title(phase_label, fontsize=12, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([NEW_AOI_LABEL[k] for k in NEW_AOI_ORDER], fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlim(-0.55, n_aoi - 0.45)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
        ax.grid(axis="y", which="major", alpha=0.35, linewidth=0.7, zorder=0)
        ax.grid(axis="y", which="minor", alpha=0.15, linewidth=0.4, zorder=0)
        ax.set_facecolor("#f9f9f9")
        ax.set_ylim(0, y_top_data)   # clamp axes NOW so tight_layout sees correct limits

        if ax is axes[0]:
            ax.set_ylabel("Dwell time (% of phase time in risky segments)", fontsize=10)
            ax.legend(fontsize=8.5, framealpha=0.9,
                      title="Condition", title_fontsize=8.5,
                      loc="upper right")

    # If any significant brackets were drawn, extend ylim to fit them
    if global_y_top > 0.0:
        axes[0].set_ylim(0, global_y_top * 1.05)
    # else: ylim was already set per-axis inside the loop from y_top_data

    fig.suptitle(
        f"Dwell time by driving phase — group level  (N={n_total})  "
        "|  RISKY intersections only  ·  phase 3 excluded\n"
        f"'On road' = LEFT + CENTER + RIGHT + L.MIR + R.MIR  ·  "
        f"gap-fill {GAP_FILL_MS} ms  ·  min glance {MIN_DUR_MS} ms  ·  "
        "bars = mean  ·  error bars = 95% CI  ·  dots = individual TPs",
        fontsize=9.5,
    )

    out_path = os.path.join(SIMP_DIR, "GROUP_aoi_dwell_by_phase_risky_onroad.png")
    fig.tight_layout(rect=[0, 0, 1, 0.94])   # reserve top 6% for suptitle

    # tight_layout triggers canvas.draw() which resets autoscale — re-apply ylim here
    final_y_top = global_y_top * 1.12 if global_y_top > 0.0 else y_top_data
    axes[0].set_ylim(0, final_y_top)
    print(f"Final ylim: 0 – {final_y_top:.1f}")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")

    # Stat table PNG (rmANOVA format)
    print("\nRunning rmANOVA statistics for stat table...")
    save_stat_table(values, tp_names, SIMP_DIR)


if __name__ == "__main__":
    main()
