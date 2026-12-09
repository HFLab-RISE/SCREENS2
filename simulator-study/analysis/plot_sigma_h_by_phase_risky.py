"""
plot_sigma_h_by_phase_risky.py

Standard Deviation of Horizontal Gaze Angle (sigH) at risky intersections,
broken down by Driving Phase (Pre-planning / Planning / Intersection) and
Condition (Baseline / Concept B / Concept A).

sigH = SD of arctan2(ET_GazeDirectionX, -ET_GazeDirectionZ) converted to degrees.
       Computed from quality-filtered (ET_GazeDirectionQuality > 0.5) samples
       during risky intersection segments, phases 0-2 only.
       Requires >= 10 valid samples per phase; otherwise NaN.

Outputs:
    TP data/Simplified/GROUP_sigma_h_by_phase_risky.png
    TP data/Simplified/GROUP_sigma_h_by_phase_risky_stattable.png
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
from statsmodels.stats.multitest import multipletests

# ── Paths & parameters ────────────────────────────────────────────────────────
BASE      = os.environ.get("SIM_STUDY_DIR", os.getcwd())
SIMP_DIR  = os.path.join(BASE, "TP data", "Simplified")
RISKY_CSV = os.path.join(BASE, "designed_risky_intersections.csv")

PHASE_COL       = "Driving_Phase"
N_INTERSECTIONS = 10
MIN_GAP         = 10
QUALITY_THRESH  = 0.5    # ET_GazeDirectionQuality threshold
MIN_SAMPLES     = 10     # minimum quality samples to compute SD for a phase cell

PHASES      = {0: "Pre-planning", 1: "Planning", 2: "Intersection"}
GROUP_EXCLUDE = {"TP5", "TP8"}
COND_ORDER  = ["Baseline", "Concept B", "Concept A"]
COND_COLORS = {
    "Baseline":  "#999999",
    "Concept B": "#4878CF",
    "Concept A": "#ff7f0e",
}

# ── Segment helpers (identical to dwell-time script) ─────────────────────────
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
def circular_std_deg(angles_rad):
    """
    Circular standard deviation (in degrees) of an array of angles in radians.
    Uses the formula: sqrt(-2 * ln(R)) where R is the mean resultant length.
    Handles ±pi wrapping correctly.
    """
    R = np.sqrt(np.mean(np.sin(angles_rad))**2 + np.mean(np.cos(angles_rad))**2)
    R = np.clip(R, 1e-10, 1.0)   # numerical safety
    return np.degrees(np.sqrt(-2.0 * np.log(R)))


def session_sigma_by_phase_risky(filepath, risk_flags):
    """
    Returns {phase_id: {'H': ..., 'V': ..., 'H_comb': ..., 'V_comb': ...}}

    Eye-relative (from GazeDirectionX/Y/Z):
      H      = SD of arctan2(GazeDirX, -GazeDirZ)   horizontal, eye-in-head
      V      = SD of arctan2(GazeDirY, -GazeDirZ)   vertical,   eye-in-head

    Combined head+eye (from GazeHeading / GazePitch in world coordinates):
      H_comb = circular SD of ET_GazeHeading         horizontal, full gaze
      V_comb = SD of ET_GazePitch                    vertical,   full gaze

    Quality filter (ET_GazeDirectionQuality > QUALITY_THRESH) applied to all.
    Returns NaN for a phase/axis if fewer than MIN_SAMPLES quality rows.
    """
    rows_ts   = []; rows_gx  = []; rows_gy    = []
    rows_gz   = []; rows_gh  = []; rows_gpitch = []
    rows_qual = []; rows_phase = []

    with open(filepath, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                gx     = float(row["ET_GazeDirectionX"])
                gy     = float(row["ET_GazeDirectionY"])
                gz     = float(row["ET_GazeDirectionZ"])
                gh     = float(row["ET_GazeHeading"])
                gpitch = float(row["ET_GazePitch"])
                qual   = float(row["ET_GazeDirectionQuality"])
                ph     = row[PHASE_COL]
                ts     = float(row["Timestamp_ms"])
            except (ValueError, KeyError):
                continue
            rows_ts.append(ts);      rows_gx.append(gx)
            rows_gy.append(gy);      rows_gz.append(gz)
            rows_gh.append(gh);      rows_gpitch.append(gpitch)
            rows_qual.append(qual);  rows_phase.append(ph)

    if not rows_ts:
        return {}

    ts_arr     = np.array(rows_ts,     dtype=float)
    gx_arr     = np.array(rows_gx,     dtype=float)
    gy_arr     = np.array(rows_gy,     dtype=float)
    gz_arr     = np.array(rows_gz,     dtype=float)
    gh_arr     = np.array(rows_gh,     dtype=float)   # radians, world coords
    gpitch_arr = np.array(rows_gpitch, dtype=float)   # radians, world coords
    qual_arr   = np.array(rows_qual,   dtype=float)
    phase_arr  = np.array(rows_phase)

    segs = trim_segments(find_segments(phase_arr))

    # Build mask: risky segments, phases 0-2 only
    mask = np.zeros(len(ts_arr), dtype=bool)
    for seg_idx, (s, e) in enumerate(segs):
        if seg_idx < len(risk_flags) and risk_flags[seg_idx] == 1:
            for i in range(s, e + 1):
                if phase_arr[i] in ("0", "1", "2"):
                    mask[i] = True

    gx_sel     = gx_arr[mask]
    gy_sel     = gy_arr[mask]
    gz_sel     = gz_arr[mask]
    gh_sel     = gh_arr[mask]
    gpitch_sel = gpitch_arr[mask]
    qual_sel   = qual_arr[mask]
    phase_sel  = phase_arr[mask]

    if len(gx_sel) < 2:
        return {}

    # Eye-relative gaze angles (degrees)
    h_angle = np.degrees(np.arctan2(gx_sel, -gz_sel))
    v_angle = np.degrees(np.arctan2(gy_sel, -gz_sel))

    result = {}
    for phase_id in PHASES:
        ph_str  = str(phase_id)
        ph_mask = (phase_sel == ph_str) & (qual_sel > QUALITY_THRESH)
        n = ph_mask.sum()
        if n >= MIN_SAMPLES:
            h      = float(np.std(h_angle[ph_mask],    ddof=1))
            v      = float(np.std(v_angle[ph_mask],    ddof=1))
            h_comb = circular_std_deg(gh_sel[ph_mask])          # radians in → degrees out
            v_comb = float(np.degrees(np.std(gpitch_sel[ph_mask], ddof=1)))
        else:
            h = v = h_comb = v_comb = np.nan
        result[phase_id] = {'H': h, 'V': v, 'H_comb': h_comb, 'V_comb': v_comb}

    return result


# ── Data collection ───────────────────────────────────────────────────────────
def collect_group_data(tp_dirs):
    """
    Returns (values, tp_names).
    values: {'H': {phase_id: {cond: [...]}},
             'V': {phase_id: {cond: [...]}}}
    """
    values = {
        ax: {ph: {c: [] for c in COND_ORDER} for ph in PHASES}
        for ax in ('H', 'V', 'H_comb', 'V_comb')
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
            phase_sigs = session_sigma_by_phase_risky(str(fp), risk_flags)
            if phase_sigs:
                cond_data[cond] = phase_sigs

        if not cond_data:
            continue
        tp_names.append(tp_dir.name)

        for cond in COND_ORDER:
            entry = cond_data.get(cond)
            for phase_id in PHASES:
                for ax in ('H', 'V', 'H_comb', 'V_comb'):
                    if entry is not None and phase_id in entry:
                        values[ax][phase_id][cond].append(entry[phase_id][ax])
                    else:
                        values[ax][phase_id][cond].append(np.nan)

    return values, tp_names


# ── Significance helpers ──────────────────────────────────────────────────────
def sig_s(p):
    if pd.isna(p): return "—"
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "ns"


def draw_bracket(ax, x1, x2, y, label, tick_h, col="black", fs=7.5):
    ax.plot([x1, x1, x2, x2],
            [y - tick_h, y, y, y - tick_h],
            lw=0.9, color=col, clip_on=True, zorder=8)
    is_sig = label not in ("n.s.", "ns", "—")
    ax.text((x1 + x2) / 2, y + tick_h * 0.3, label,
            ha="center", va="bottom", fontsize=fs, clip_on=True, zorder=8,
            color=col if is_sig else "#666666",
            fontweight="bold" if is_sig else "normal")


# ── Main bar-chart figure ─────────────────────────────────────────────────────
def plot_sigma(values_ax, tp_names, out_dir, axis_name, ylabel, out_filename):
    """
    One grouped-bar panel per phase.
    axis_name : 'horizontal' or 'vertical'  (used in title)
    ylabel     : y-axis label string
    out_filename : PNG basename
    """
    n_phases = len(PHASES)
    n_conds  = len(COND_ORDER)
    bar_w    = 0.22
    offsets  = np.linspace(-(n_conds - 1) / 2, (n_conds - 1) / 2, n_conds) * bar_w * 1.25

    fig, axes = plt.subplots(1, n_phases, figsize=(4.2 * n_phases, 5.2),
                             sharey=True)

    global_y_top = 0.0

    for col_idx, (phase_id, phase_label) in enumerate(PHASES.items()):
        ax = axes[col_idx]
        xc = {}

        for ci, cond in enumerate(COND_ORDER):
            x   = 1 + offsets[ci]
            xc[cond] = x
            vals = [v for v in values_ax[phase_id][cond] if not np.isnan(v)]
            if not vals:
                continue

            mean_v = np.mean(vals)
            n_v    = len(vals)
            se_v   = np.std(vals, ddof=1) / np.sqrt(n_v)
            ci_v   = se_v * stats.t.ppf(0.975, df=n_v - 1)

            ax.bar(x, mean_v, width=bar_w * 0.9,
                   color=COND_COLORS[cond], alpha=0.85,
                   edgecolor="white", linewidth=0.6, zorder=3)
            ax.errorbar(x, mean_v, yerr=ci_v,
                        fmt="none", color="#666666",
                        capsize=3, capthick=0.8, elinewidth=0.8, zorder=4)

            jitter = np.random.default_rng(phase_id * 10 + ci).uniform(
                -bar_w * 0.28, bar_w * 0.28, len(vals))
            for v, jit in zip(vals, jitter):
                ax.scatter(x + jit, v, s=18, color=COND_COLORS[cond],
                           edgecolors="white", linewidths=0.4,
                           alpha=0.75, zorder=5)
                global_y_top = max(global_y_top, v)

            ax.text(x, mean_v, f"{mean_v:.1f}",
                    ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold", color="black", zorder=6, clip_on=True)

        # Holm-corrected pairwise brackets
        pairs = [("Baseline", "Concept B"),
                 ("Baseline", "Concept A"),
                 ("Concept B", "Concept A")]
        p_raw = []
        for (c1, c2) in pairs:
            v1 = np.array(values_ax[phase_id][c1], dtype=float)
            v2 = np.array(values_ax[phase_id][c2], dtype=float)
            ok = ~(np.isnan(v1) | np.isnan(v2))
            if ok.sum() >= 3:
                _, p = stats.ttest_rel(v1[ok], v2[ok])
                p_raw.append(float(p))
            else:
                p_raw.append(np.nan)

        valid = ~np.isnan(np.array(p_raw))
        p_adj = np.array(p_raw, dtype=float)
        if valid.sum() > 0:
            _, p_adj_v, _, _ = multipletests(
                np.array(p_raw)[valid], alpha=0.05, method="holm")
            p_adj[valid] = p_adj_v

        y_data_max = max(
            (max((v for v in values_ax[phase_id][c] if not np.isnan(v)), default=0)
             for c in COND_ORDER),
            default=0)
        tick_h = y_data_max * 0.04 if y_data_max > 0 else 0.5
        brk_y  = y_data_max * 1.10

        for i, ((c1, c2), p_adj_val) in enumerate(zip(pairs, p_adj)):
            if np.isnan(p_adj_val):
                continue
            draw_bracket(ax, xc[c1], xc[c2], brk_y + tick_h * i * 2.5,
                         sig_s(p_adj_val), tick_h)

        ax.set_xticks([1])
        ax.set_xticklabels([phase_label], fontsize=9.5)
        ax.set_xlim(0.55, 1.45)
        ax.set_xlabel("")
        if col_idx == 0:
            ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    y_top = max(global_y_top * 1.55, 5.0)
    axes[0].set_ylim(0, y_top)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COND_COLORS[c], alpha=0.85)
               for c in COND_ORDER]
    fig.legend(handles, COND_ORDER,
               loc="upper center", ncol=n_conds,
               bbox_to_anchor=(0.5, 1.01),
               fontsize=9, frameon=False)

    n_tp = len(tp_names)
    fig.suptitle(
        f"Standard deviation of {axis_name} gaze angle at RISKY Intersections\n"
        f"N={n_tp}, phases 0-2  |  bars = mean +/- 95% CI, dots = individual TPs",
        fontsize=9.5, y=1.06,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    axes[0].set_ylim(0, y_top)

    out_path = os.path.join(out_dir, out_filename)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Stat table (rmANOVA) ──────────────────────────────────────────────────────
def save_stat_table(values_ax, tp_names, out_dir, axis_name, out_filename):
    """
    2-way rmANOVA (Condition x Phase) + Holm-corrected post-hocs.
    axis_name   : 'horizontal' or 'vertical'
    out_filename: PNG basename
    """
    HDR_COLOR = "#2c5f8a"
    HDR_FG    = "white"
    n_total   = len(tp_names)

    # ── Build long-format DataFrame ──────────────────────────────────────────
    records = []
    for i, tp in enumerate(tp_names):
        for phase_id, phase_label in PHASES.items():
            for cond in COND_ORDER:
                records.append({
                    "Participant": tp,
                    "Condition":  cond,
                    "Phase":      phase_label,
                    "sig_gaze":   float(values_ax[phase_id][cond][i]),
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

    # ── Listwise completeness ─────────────────────────────────────────────────
    pivot = df.pivot_table(
        index="Participant", columns=["Condition", "Phase"],
        values="sig_gaze", aggfunc="mean")
    complete_ids = pivot.dropna().index
    sub_c  = df[df["Participant"].isin(complete_ids)].copy()
    n_comp = int(sub_c["Participant"].nunique())
    print(f"  SD {axis_name}: n_complete={n_comp}/{n_total}")

    # ── rmANOVA ──────────────────────────────────────────────────────────────
    anova_collected    = []
    cond_ph_collected  = []
    phase_ph_collected = []
    effects_order      = ["Condition", "Phase", "Condition * Phase"]

    if n_comp >= 3:
        try:
            aov = pg.rm_anova(data=sub_c, dv="sig_gaze",
                              within=["Condition", "Phase"],
                              subject="Participant",
                              correction=True, detailed=True)
            for _, row in aov.iterrows():
                p, eps, gg = p_rep(row)
                anova_collected.append({
                    "effect": str(row["Source"]),
                    "F":      float(row["F"]),
                    "df_num": float(row["ddof1"]),
                    "df_den": float(row["ddof2"]),
                    "eps": eps, "gg": gg, "p": p,
                    "ng2": float(row.get("ng2", np.nan)),
                    "sig": sig_s(p),
                })
        except Exception as ex:
            print(f"  rmANOVA failed: {ex}")
            for eff in effects_order:
                anova_collected.append({
                    "effect": eff,
                    "F": np.nan, "df_num": np.nan, "df_den": np.nan,
                    "eps": np.nan, "gg": False, "p": np.nan,
                    "ng2": np.nan, "sig": "—",
                })

        # Post-hoc: Condition (averaged over phases)
        sub_cnd = (sub_c.groupby(["Participant", "Condition"], as_index=False)
                        ["sig_gaze"].mean())
        try:
            ph_c = pg.pairwise_tests(
                data=sub_cnd, dv="sig_gaze", within="Condition",
                subject="Participant", parametric=True, padjust="holm")
            for _, row in ph_c.iterrows():
                cond_ph_collected.append({
                    "A": str(row["A"]), "B": str(row["B"]),
                    "t":      float(row["T"]),
                    "df":     float(row["dof"]),
                    "g":      float(row.get("hedges", np.nan)),
                    "p_unc":  float(row.get("p_unc", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig":    sig_s(float(row.get("p_corr", row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            print(f"  Condition post-hoc failed: {ex}")

        # Post-hoc: Phase (averaged over conditions)
        sub_ph = (sub_c.groupby(["Participant", "Phase"], as_index=False)
                       ["sig_gaze"].mean())
        try:
            ph_p = pg.pairwise_tests(
                data=sub_ph, dv="sig_gaze", within="Phase",
                subject="Participant", parametric=True, padjust="holm")
            for _, row in ph_p.iterrows():
                phase_ph_collected.append({
                    "A": str(row["A"]), "B": str(row["B"]),
                    "t":      float(row["T"]),
                    "df":     float(row["dof"]),
                    "g":      float(row.get("hedges", np.nan)),
                    "p_unc":  float(row.get("p_unc", np.nan)),
                    "p_holm": float(row.get("p_corr", row.get("p_unc", np.nan))),
                    "sig":    sig_s(float(row.get("p_corr", row.get("p_unc", 1.0)))),
                })
        except Exception as ex:
            print(f"  Phase post-hoc failed: {ex}")
    else:
        print("  Skipping rmANOVA (n_comp < 3)")
        for eff in effects_order:
            anova_collected.append({
                "effect": eff,
                "F": np.nan, "df_num": np.nan, "df_den": np.nan,
                "eps": np.nan, "gg": False, "p": np.nan,
                "ng2": np.nan, "sig": "—",
            })

    # ── Build ANOVA table rows ────────────────────────────────────────────────
    anova_cols = ["Effect", "F", "df", "ε", "η²p",
                  "p (GG-corr\nwhere ε<1)", ""]
    anova_data, anova_bgs = [], []
    BG_ANOVA = "#eef4fb"

    for r in anova_collected:
        F_s   = f"{r['F']:.3f}"  if not np.isnan(r["F"])    else "—"
        df_s  = (f"({r['df_num']:.0f}, {r['df_den']:.1f})"
                 if not np.isnan(r["df_num"]) else "—")
        eps_s = f"{r['eps']:.3f}" if not np.isnan(r["eps"]) else "—"
        p_s   = f"{r['p']:.4f}"  if not np.isnan(r["p"])   else "—"
        ng2_s = f"{r['ng2']:.3f}" if not np.isnan(r["ng2"]) else "—"
        anova_data.append([r["effect"], F_s, df_s, eps_s, ng2_s, p_s, r["sig"]])
        anova_bgs.append([BG_ANOVA] * len(anova_cols))

    # ── Build post-hoc table rows ─────────────────────────────────────────────
    ph_cols = ["Factor", "Contrast", "t", "df",
               "Hedges g", "p (uncorr)", "p (Holm)", ""]
    ph_data, ph_bgs = [], []
    BG_COND  = "#fff8ee"
    BG_PHASE = "#f0f5ff"

    for r in cond_ph_collected:
        g_s     = f"{r['g']:+.3f}"    if not np.isnan(r["g"])     else "—"
        p_unc_s = f"{r['p_unc']:.4f}" if not np.isnan(r["p_unc"]) else "—"
        ph_data.append(["Condition", f"{r['A']}  vs  {r['B']}",
                        f"{r['t']:+.3f}", f"{r['df']:.0f}",
                        g_s, p_unc_s, f"{r['p_holm']:.4f}", r["sig"]])
        ph_bgs.append([BG_COND] * len(ph_cols))

    for r in phase_ph_collected:
        g_s     = f"{r['g']:+.3f}"    if not np.isnan(r["g"])     else "—"
        p_unc_s = f"{r['p_unc']:.4f}" if not np.isnan(r["p_unc"]) else "—"
        ph_data.append(["Phase", f"{r['A']}  vs  {r['B']}",
                        f"{r['t']:+.3f}", f"{r['df']:.0f}",
                        g_s, p_unc_s, f"{r['p_holm']:.4f}", r["sig"]])
        ph_bgs.append([BG_PHASE] * len(ph_cols))

    # ── Render figure ─────────────────────────────────────────────────────────
    n_anova  = len(anova_data)
    n_ph     = len(ph_data)
    row_h    = 0.38
    hdr_h    = 0.50
    total_h  = (n_anova + 1)*row_h + hdr_h + (n_ph + 1)*row_h + hdr_h + 1.20
    fig      = plt.figure(figsize=(14, total_h))

    def add_section(ax_rect, title, col_labels, cell_data, cell_bgs, col_widths):
        ax = fig.add_axes(ax_rect)
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=10, fontweight="bold",
                         loc="left", pad=6, color="#222222")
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
    gap        = 0.06
    ph_frac    = (n_ph + 1)    * row_h / total_h
    anova_frac = (n_anova + 1) * row_h / total_h
    hdr_frac   = hdr_h / total_h

    ph_top    = margin_b + ph_frac + hdr_frac * 0.6
    anova_bot = ph_top + gap
    anova_top = anova_bot + anova_frac + hdr_frac * 0.6

    ph_rect    = [0.01, margin_b, 0.98, ph_frac + hdr_frac * 0.6]
    anova_rect = [0.01, anova_bot, 0.98, anova_frac + hdr_frac * 0.6]

    # Post-hoc title in gap
    fig.text(0.02, ph_top + gap * 0.5,
             "Post-hoc pairwise contrasts (Holm-corrected within each factor)",
             fontsize=12, fontweight="bold", va="center", color="#222222")

    # ANOVA table
    anova_tbl = add_section(anova_rect, "",
                            anova_cols, anova_data, anova_bgs,
                            [0.20, 0.09, 0.14, 0.07, 0.08, 0.15, 0.06])

    # Colour η²p: medium >= 0.06 green, large >= 0.14 bold green
    ETA_COL = anova_cols.index("η²p")
    for i, row in enumerate(anova_data):
        try:
            eta_val = float(row[ETA_COL])
        except (ValueError, TypeError):
            continue
        if eta_val >= 0.14:
            anova_tbl[(i + 1, ETA_COL)].set_text_props(
                color="#1b5e20", fontweight="bold")
        elif eta_val >= 0.06:
            anova_tbl[(i + 1, ETA_COL)].set_text_props(color="#2e7d32")

    # Post-hoc table
    ph_tbl = add_section(ph_rect, "",
                         ph_cols, ph_data, ph_bgs,
                         [0.10, 0.22, 0.08, 0.06, 0.10, 0.10, 0.10, 0.06])

    # Colour Hedges g
    G_COL = ph_cols.index("Hedges g")
    for i, row in enumerate(ph_data):
        try:
            g_val = float(row[G_COL])
        except (ValueError, TypeError):
            continue
        if abs(g_val) >= 0.8:
            ph_tbl[(i + 1, G_COL)].set_text_props(
                color="#1b5e20", fontweight="bold")
        elif abs(g_val) >= 0.5:
            ph_tbl[(i + 1, G_COL)].set_text_props(color="#2e7d32")

    suptitle_y = min(anova_top + 0.06, 0.998)
    fig.suptitle(
        f"rmANOVA — Standard deviation of {axis_name} gaze angle at RISKY Intersections  "
        f"(N={n_total}, phases 0-2, TP5 & TP8 excluded)",
        fontsize=12, fontweight="bold", y=suptitle_y,
    )

    out_path = os.path.join(out_dir, out_filename)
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

    print("Collecting SD gaze data (risky segments, phases 0-2, quality > 0.5)...")
    values, tp_names = collect_group_data(tp_dirs)
    print(f"Participants: {tp_names}")

    out_dir = os.path.join(SIMP_DIR)

    for axis_key, axis_name, ylabel, plot_fn, tbl_fn in [
        ("H", "horizontal",
         "SD horizontal gaze angle (deg)",
         "GROUP_sigma_h_by_phase_risky.png",
         "GROUP_sigma_h_by_phase_risky_stattable.png"),
        # ("V", "vertical (eye-in-head)",
        #  "SD vertical gaze angle — eye-in-head (deg)",
        #  "GROUP_sigma_v_by_phase_risky.png",
        #  "GROUP_sigma_v_by_phase_risky_stattable.png"),
        # ("H_comb", "horizontal (head+eye combined)",
        #  "SD horizontal gaze angle — head+eye combined (deg)",
        #  "GROUP_sigma_h_comb_by_phase_risky.png",
        #  "GROUP_sigma_h_comb_by_phase_risky_stattable.png"),
        # ("V_comb", "vertical (head+eye combined)",
        #  "SD vertical gaze angle — head+eye combined (deg)",
        #  "GROUP_sigma_v_comb_by_phase_risky.png",
        #  "GROUP_sigma_v_comb_by_phase_risky_stattable.png"),
    ]:
        print(f"\nPlotting {axis_name} SD gaze chart...")
        plot_sigma(values[axis_key], tp_names, out_dir, axis_name, ylabel, plot_fn)

        print(f"Running rmANOVA statistics ({axis_name})...")
        save_stat_table(values[axis_key], tp_names, out_dir, axis_name, tbl_fn)


if __name__ == "__main__":
    main()
