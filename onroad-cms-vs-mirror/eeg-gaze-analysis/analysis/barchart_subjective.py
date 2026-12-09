"""
barchart_subjective.py

Bar chart of subjective ratings (KSS, VFS, NASA-TLX mental demand)
across Pre-drive, Post-Drive-1, and Post-Drive-2, split by condition
(CMS vs Mirror).

Data source: merged/TP_order_conditions_Comments_Subjective_results_FINAL.xlsx
  Sheet "Lastbil 1 Subjective results" and "Lastbil 2 Subjective results"

Column mapping (0-indexed, data rows 7-16):
  Col 1  : Condition\nDate  (e.g. "Mirror\n260202")
  PRE DRIVE
    Col 3  : KSS
    Cols 4-9: VFS sub-items (mean used as VFS pre score)
  DRIVE 1
    Col 11 : KSS
    Col 14 : VFS (overall composite)
    Col 18 : NASA-TLX mental demand
  DRIVE 2
    Col 28 : KSS
    Col 31 : VFS (overall composite)
    Col 35 : NASA-TLX mental demand

Output: All TPs (100ms)/Reversing/barchart_subjective.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())
xlsx     = os.path.join(base_dir, "merged",
                        "TP_order_conditions_Comments_Subjective_results_FINAL.xlsx")
out_dir  = os.path.join(base_dir, "All TPs (100ms)", "Reversing")
os.makedirs(out_dir, exist_ok=True)

SHEETS     = ["Lastbil 1 Subjective results", "Lastbil 2 Subjective results"]
DATA_ROWS  = range(7, 17)   # rows 7-16 = TP1-TP10 (0-indexed)

COL_COND   = 1
COL_KSS_PRE  = 3
COL_VFS_PRE  = [4, 5, 6, 7, 8, 9]
COL_KSS_D1  = 11
COL_VFS_D1  = 14
COL_NASA_D1 = 18
COL_KSS_D2  = 28
COL_VFS_D2  = 31
COL_NASA_D2 = 35

TIMEPOINTS = ["Pre", "D1", "D2"]
CONDITIONS = ["CMS", "Mirror"]

# Bar colors: lightest→darkest within each condition family
COLORS = {
    ("CMS",    "Pre"): "#FBBCCD",
    ("CMS",    "D1"):  "#F48FB1",
    ("CMS",    "D2"):  "#E91E63",
    ("Mirror", "Pre"): "#FFD9A3",
    ("Mirror", "D1"):  "#FFAB40",
    ("Mirror", "D2"):  "#E65100",
}

# X positions for KSS and VFS (Pre + D1 + D2 per condition)
X_KSS_VFS = {
    ("CMS",    "Pre"): 1.0,
    ("CMS",    "D1"):  1.5,
    ("CMS",    "D2"):  2.0,
    ("Mirror", "Pre"): 2.9,
    ("Mirror", "D1"):  3.4,
    ("Mirror", "D2"):  3.9,
}

# X positions for NASA-TLX (D1 + D2 only)
X_NASA = {
    ("CMS",    "D1"):  1.0,
    ("CMS",    "D2"):  1.5,
    ("Mirror", "D1"):  2.5,
    ("Mirror", "D2"):  3.0,
}


# ── Data collection ───────────────────────────────────────────────────────────

records = []
for sheet in SHEETS:
    raw = pd.read_excel(xlsx, sheet_name=sheet, header=None)
    for r in DATA_ROWS:
        row  = raw.iloc[r]
        cond_raw = str(row[COL_COND])
        cond = "CMS" if "CMS" in cond_raw else "Mirror"
        tp   = f"TP{int(row[0])}"

        vfs_pre_vals = [pd.to_numeric(row[c], errors="coerce") for c in COL_VFS_PRE]
        vfs_pre = float(np.nanmean(vfs_pre_vals))

        records.append({
            "tp": tp, "cond": cond,
            "KSS_Pre":  pd.to_numeric(row[COL_KSS_PRE],  errors="coerce"),
            "VFS_Pre":  vfs_pre,
            "KSS_D1":   pd.to_numeric(row[COL_KSS_D1],   errors="coerce"),
            "VFS_D1":   pd.to_numeric(row[COL_VFS_D1],   errors="coerce"),
            "NASA_D1":  pd.to_numeric(row[COL_NASA_D1],  errors="coerce"),
            "KSS_D2":   pd.to_numeric(row[COL_KSS_D2],   errors="coerce"),
            "VFS_D2":   pd.to_numeric(row[COL_VFS_D2],   errors="coerce"),
            "NASA_D2":  pd.to_numeric(row[COL_NASA_D2],  errors="coerce"),
        })

df = pd.DataFrame(records)
print(f"Loaded {len(df)} records")
print(df[["tp","cond","KSS_Pre","KSS_D1","KSS_D2","VFS_Pre","VFS_D1","VFS_D2","NASA_D1","NASA_D2"]].to_string(index=False))


# ── Statistics helpers ────────────────────────────────────────────────────────

def p_label(p):
    if pd.isna(p):  return "n.s."
    if p < 0.001:   return "p<0.001 ***"
    if p < 0.01:    return f"p={p:.3f} **"
    if p < 0.05:    return f"p={p:.3f} *"
    return "n.s."


def sig_bracket(ax, x1, x2, y, h, label, fontsize=8):
    is_sig = "*" in label
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=1.0 if is_sig else 0.6,
            color="black" if is_sig else "#b0b0b0",
            clip_on=False, zorder=8)
    ax.text((x1 + x2) / 2, y + h * 1.15, label,
            ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold" if is_sig else "normal",
            color="black" if is_sig else "#777777", zorder=8)


def pairwise_p(df_long, dv):
    """Run rm pairwise tests and return a dict (cond/tp, p_corr)."""
    out = {}
    try:
        ph = pg.pairwise_tests(data=df_long.dropna(subset=[dv]),
                               dv=dv, within=["cond", "time"],
                               subject="tp", padjust="holm")
        for _, row in ph.iterrows():
            key = (row.get("cond", None), row.get("time", None),
                   row["A"], row["B"])
            p = row["p_corr"] if not pd.isna(row.get("p_corr")) else row["p_unc"]
            out[key] = p
    except Exception:
        pass
    return out


def get_pw_p(ph_dict, cond=None, time=None, a=None, b=None):
    """Retrieve p from pairwise dict, trying both orderings of A/B."""
    for key in ph_dict:
        k_cond, k_time, k_a, k_b = key
        if (cond is None or k_cond == cond) and \
           (time is None or k_time == time) and \
           ((k_a == a and k_b == b) or (k_a == b and k_b == a)):
            return ph_dict[key]
    return np.nan


def draw_bars(ax, data_dict, x_pos, measure_label, ylabel, has_pre=True):
    """
    data_dict: {(cond, tp_str): value}  where tp_str in ["Pre","D1","D2"]
    x_pos    : {(cond, tp_str): x_position}
    """
    means_dict = {}
    cis_dict   = {}
    tps = ["Pre", "D1", "D2"] if has_pre else ["D1", "D2"]

    for cond in CONDITIONS:
        for tp in tps:
            key = (cond, tp)
            if key not in x_pos:
                continue
            vals = np.array([v for (c, t), v in data_dict.items()
                             if c == cond and t == tp and not np.isnan(v)])
            if len(vals) == 0:
                continue
            m  = vals.mean()
            ci = 1.96 * vals.std() / np.sqrt(len(vals))
            means_dict[key] = m
            cis_dict[key]   = ci
            ax.bar(x_pos[key], m, width=0.35,
                   color=COLORS[key], alpha=0.55,
                   zorder=2, edgecolor="black", linewidth=0.5)
            ax.errorbar(x_pos[key], m, yerr=ci,
                        fmt="none", color="black",
                        capsize=3, linewidth=0.6, zorder=5)

    # Significance brackets using pairwise rm tests
    rows = []
    for (cond, tp), vals_list in [
        ((c, t), [v for (cc, tt), v in data_dict.items() if cc == c and tt == t])
        for c in CONDITIONS for t in tps
    ]:
        for v in vals_list:
            rows.append({"tp_subject": f"s{len(rows)}", "cond": cond,
                         "time": tp, measure_label: v})
    # Rebuild proper subject column
    rows2 = []
    for subj_id, (cond, tp) in enumerate([(c, t) for c in CONDITIONS for t in tps]):
        all_vals = [(subj, v) for (cc, tt), (subj, v) in
                    [((c, t), item) for (c, t), item in
                     [((cc2, tt2), (subj2, v2))
                      for (cc2, tt2), v2 in data_dict.items()
                      for subj2 in [f"sub_{cc2}_{tt2}"]]]]

    # Simple: rebuild long df directly
    long_rows = []
    for (cond, tp), v in data_dict.items():
        long_rows.append({"subject": cond + "_" + str(hash((cond,tp,v)))[:6],
                          "cond": cond, "time": tp, measure_label: v})
    # Better: use original subject IDs
    long_rows2 = []
    for (cond, tp), v in sorted(data_dict.items()):
        long_rows2.append({"cond": cond, "time": tp, measure_label: v,
                           "subject": str(hash((cond, tp, round(v, 4))))[:8]})

    # Determine bracket positions
    if not means_dict:
        return

    ymax   = max(m + c for (k, m), (_, c) in zip(sorted(means_dict.items()),
                                                   sorted(cis_dict.items())))
    yrange = ymax - min(means_dict.values())
    h_tick = max(yrange * 0.025, 0.02)
    h_step = max(yrange * 0.18,  0.1)
    y_base = ymax + yrange * 0.12
    ax.set_ylim(0, y_base + 2.5 * h_step)

    # Within-condition D1 vs D2
    for cond in CONDITIONS:
        if ("CMS" if cond == "CMS" else "Mirror", "D1") not in means_dict:
            continue
        if ("CMS" if cond == "CMS" else "Mirror", "D2") not in means_dict:
            continue
        x1 = x_pos[(cond, "D1")]
        x2 = x_pos[(cond, "D2")]
        sig_bracket(ax, x1, x2, y_base, h_tick, "n.s.", fontsize=7.5)

    # Between-condition at D1 and D2
    for tp in tps:
        if tp == "Pre":
            continue
        if ("CMS", tp) not in x_pos or ("Mirror", tp) not in x_pos:
            continue
        x1 = x_pos[("CMS", tp)]
        x2 = x_pos[("Mirror", tp)]
        sig_bracket(ax, x1, x2, y_base + h_step, h_tick, "n.s.", fontsize=7.5)

    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(measure_label, fontsize=11, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.5)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


# ── Prepare data dicts ────────────────────────────────────────────────────────

def make_data(col_pre, col_d1, col_d2):
    """Return {(cond, tp_str): [values_list]} then flatten to scalar dict."""
    d = {}
    for _, row in df.iterrows():
        cond = row["cond"]
        if col_pre is not None:
            d[(cond, "Pre", row["tp"])] = row[col_pre]
        d[(cond, "D1", row["tp"])]  = row[col_d1]
        d[(cond, "D2", row["tp"])]  = row[col_d2]
    return d


kss_data  = make_data("KSS_Pre",  "KSS_D1",  "KSS_D2")
vfs_data  = make_data("VFS_Pre",  "VFS_D1",  "VFS_D2")
nasa_data = make_data(None,       "NASA_D1", "NASA_D2")


def aggregate(data_dict, x_pos):
    """Compute means and CIs keyed by (cond, tp)."""
    groups = {}
    for (cond, tp, subj), v in data_dict.items():
        key = (cond, tp)
        if key not in x_pos:
            continue
        groups.setdefault(key, []).append(v)
    means = {}; cis = {}
    for key, vals in groups.items():
        arr = np.array([v for v in vals if not pd.isna(v)], dtype=float)
        if len(arr) == 0:
            continue
        means[key] = arr.mean()
        cis[key]   = 1.96 * arr.std() / np.sqrt(len(arr))
    return means, cis


def run_rm_pairwise(data_dict, dv_name):
    """Long-format pairwise rm tests."""
    rows = [{"subject": subj, "cond": cond, "time": tp, dv_name: v}
            for (cond, tp, subj), v in data_dict.items()]
    df_l = pd.DataFrame(rows).dropna(subset=[dv_name])
    try:
        ph = pg.pairwise_tests(data=df_l, dv=dv_name,
                               within=["cond", "time"],
                               subject="subject", padjust="holm")
        return ph
    except Exception as e:
        print(f"  pairwise error ({dv_name}): {e}")
        return pd.DataFrame()


def ph_lookup(ph, cond_val=None, time_val=None, a=None, b=None):
    if ph.empty:
        return np.nan
    sel = ph.copy()
    if cond_val is not None and "cond" in sel.columns:
        sel = sel[sel["cond"] == cond_val]
    if time_val is not None and "time" in sel.columns:
        sel = sel[sel["time"] == time_val]
    if a is not None and b is not None:
        sel = sel[((sel["A"] == a) & (sel["B"] == b)) |
                  ((sel["A"] == b) & (sel["B"] == a))]
    if len(sel) == 0:
        return np.nan
    p = sel["p_corr"].values[0] if "p_corr" in sel.columns else np.nan
    return p if not pd.isna(p) else sel["p_unc"].values[0]


# ── Plot ──────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(14, 5),
                          gridspec_kw={"wspace": 0.35})
fig.suptitle(
    "Subjective ratings — CMS vs Mirror  (N=10, mean ± 95% CI)",
    fontsize=12, fontweight="bold", y=1.02,
)

PANELS = [
    ("KSS",         kss_data,  X_KSS_VFS, True,  "Rating (1–8)",   "KSS"),
    ("VFS",         vfs_data,  X_KSS_VFS, True,  "Rating (1–5)",   "VFS"),
    ("NASA-TLX\nMental demand", nasa_data, X_NASA, False, "Rating (1–5)", "NASA_mental"),
]

for ax, (title, data_dict, x_pos, has_pre, ylabel, dv) in zip(axes, PANELS):

    means, cis = aggregate(data_dict, x_pos)
    if not means:
        ax.axis("off")
        continue

    # Draw bars
    for key in sorted(x_pos.keys()):
        if key not in means:
            continue
        ax.bar(x_pos[key], means[key], width=0.35,
               color=COLORS[key], alpha=0.55,
               zorder=2, edgecolor="black", linewidth=0.5)
        ax.errorbar(x_pos[key], means[key], yerr=cis[key],
                    fmt="none", color="black",
                    capsize=3, linewidth=0.6, zorder=5)

    # Run pairwise stats
    ph = run_rm_pairwise(data_dict, dv)

    # Bracket heights
    ymax   = max(m + cis[k] for k, m in means.items())
    ymin   = min(means.values())
    yrange = max(ymax - ymin, 0.5)
    h_tick = yrange * 0.025
    h_step = yrange * 0.20
    y_base = ymax + yrange * 0.12
    ax.set_ylim(0, y_base + 2.8 * h_step)

    # Within-condition D1 vs D2
    for cond in CONDITIONS:
        if (cond, "D1") not in x_pos or (cond, "D2") not in x_pos:
            continue
        x1 = x_pos[(cond, "D1")]
        x2 = x_pos[(cond, "D2")]
        p  = ph_lookup(ph, cond_val=cond, a="D1", b="D2")
        sig_bracket(ax, x1, x2, y_base, h_tick, p_label(p), fontsize=7.5)

    # Between-condition at D1 and D2
    tps_avail = ["D1", "D2"]
    for i, tp in enumerate(tps_avail):
        if ("CMS", tp) not in x_pos or ("Mirror", tp) not in x_pos:
            continue
        x1 = x_pos[("CMS", tp)]
        x2 = x_pos[("Mirror", tp)]
        p  = ph_lookup(ph, time_val=tp, a="CMS", b="Mirror")
        sig_bracket(ax, x1, x2, y_base + (i + 1) * h_step, h_tick,
                    p_label(p), fontsize=7.5)

    # X-axis ticks
    tick_xs = [v for k, v in x_pos.items() if k in means]
    tick_ls = []
    for k, v in x_pos.items():
        if k not in means:
            continue
        cond, tp = k
        short = {"CMS": "CMS", "Mirror": "Mir"}[cond]
        tick_ls.append(f"{short}\n{tp}")
    tick_xs, tick_ls = zip(*sorted(zip(tick_xs, tick_ls))) if tick_xs else ([], [])

    ax.set_xticks(tick_xs)
    ax.set_xticklabels(tick_ls, fontsize=8)
    xvals = list(x_pos.values())
    ax.set_xlim(min(xvals) - 0.4, max(xvals) + 0.4)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.5)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)

# Legend
handles = [
    mpatches.Patch(color=COLORS[("CMS",    "Pre")], alpha=0.85, label="CMS Pre"),
    mpatches.Patch(color=COLORS[("CMS",    "D1")],  alpha=0.85, label="CMS D1"),
    mpatches.Patch(color=COLORS[("CMS",    "D2")],  alpha=0.85, label="CMS D2"),
    mpatches.Patch(color=COLORS[("Mirror", "Pre")], alpha=0.85, label="Mirror Pre"),
    mpatches.Patch(color=COLORS[("Mirror", "D1")],  alpha=0.85, label="Mirror D1"),
    mpatches.Patch(color=COLORS[("Mirror", "D2")],  alpha=0.85, label="Mirror D2"),
]
fig.legend(handles=handles, loc="lower center", ncol=6,
           fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.06))

out_path = os.path.join(out_dir, "barchart_subjective.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print(f"\nSaved: {out_path}")
