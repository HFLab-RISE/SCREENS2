"""
task_duration_reversing_only.py

Reversing-only version of task_duration_plot_clean.py — no legend.
Includes rm-ANOVA significance brackets (same style as dwell chart).
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pingouin as pg

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE_DIR   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
OUT_DIR    = os.path.join(BASE_DIR, "All TPs (100ms)", "Reversing")
os.makedirs(OUT_DIR, exist_ok=True)

TP_LABELS = [f"TP{i}" for i in range(1, 11)]

SECTION_MARKERS = {"reversing": ("START_REVERSE", "END_REVERSE")}
BAR_KEYS = [("CMS", 1), ("CMS", 2), ("Mirror", 1), ("Mirror", 2)]
X_POS    = [1.0, 1.6, 2.5, 3.1]
BAR_COLOR = {
    ("CMS",    1): "#F48FB1",
    ("CMS",    2): "#E91E63",
    ("Mirror", 1): "#FFAB40",
    ("Mirror", 2): "#E65100",
}


def get_duration_ms(fpath):
    sm, em_str = SECTION_MARKERS["reversing"]
    try:
        df = pd.read_csv(fpath, low_memory=False, usecols=["Timestamp", "EventMarker"])
    except Exception:
        return None
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    em = df["EventMarker"].astype(str)
    s_rows = df[em.str.contains(sm,     na=False)]
    e_rows = df[em.str.contains(em_str, na=False)]
    if len(s_rows) == 0 or len(e_rows) == 0:
        return None
    return float(e_rows["Timestamp"].iloc[0] - s_rows["Timestamp"].iloc[0])


def collect_durations():
    rows = []
    for tp in TP_LABELS:
        for cond, drv in BAR_KEYS:
            fname = f"{tp}_{cond}_drive{drv}.csv"
            fpath = os.path.join(MERGED_DIR, fname)
            if not os.path.exists(fpath):
                rows.append({"tp": tp, "cond": cond, "drive": drv, "duration_ms": np.nan})
                continue
            dur = get_duration_ms(fpath)
            rows.append({"tp": tp, "cond": cond, "drive": drv,
                         "duration_ms": dur if dur is not None else np.nan})
    return pd.DataFrame(rows)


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


def plot_durations(df):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    df = df.copy()
    df["dur"] = df["duration_ms"] / 1000

    x_map    = {k: x for k, x in zip(BAR_KEYS, X_POS)}
    x_labels = {x: f"{c}\nD{d}" for (c, d), x in zip(BAR_KEYS, X_POS)}

    # ── ANOVA & pairwise ──────────────────────────────────────────────────────
    df_long = df.rename(columns={"cond": "Mirror", "tp": "subject"}).copy()
    df_long["Drive"] = df_long["drive"].apply(lambda x: f"D{x}")

    ph_md = pg.pairwise_tests(data=df_long.dropna(subset=["dur"]),
                               dv="dur", within=["Mirror", "Drive"],
                               subject="subject", padjust="holm")
    ph_dm = pg.pairwise_tests(data=df_long.dropna(subset=["dur"]),
                               dv="dur", within=["Drive", "Mirror"],
                               subject="subject", padjust="holm")

    def _ph_p(df_ph, contrast, col, level):
        sel = df_ph[(df_ph["Contrast"] == contrast) & (df_ph[col] == level)]
        if len(sel) == 0:
            return np.nan
        pval = sel["p_corr"].values[0] if "p_corr" in sel.columns else np.nan
        return pval if not pd.isna(pval) else sel["p_unc"].values[0]

    p_cms_drives = _ph_p(ph_md, "Mirror * Drive", "Mirror", "CMS")
    p_mir_drives = _ph_p(ph_md, "Mirror * Drive", "Mirror", "Mirror")
    p_d1_mirror  = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D1")
    p_d2_mirror  = _ph_p(ph_dm, "Drive * Mirror", "Drive",  "D2")

    brackets = [
        (X_POS[0], X_POS[1], 0,   p_cms_drives),
        (X_POS[2], X_POS[3], 0,   p_mir_drives),
        (X_POS[0], X_POS[2], 1.0, p_d1_mirror),
        (X_POS[1], X_POS[3], 1.6, p_d2_mirror),
    ]

    # ── Bars ──────────────────────────────────────────────────────────────────
    means = []; cis = []
    for xi, key in enumerate(BAR_KEYS):
        cond, drv = key
        col = df.loc[(df["cond"] == cond) & (df["drive"] == drv), "dur"].dropna()
        m   = col.mean()
        ci  = 1.96 * col.std() / np.sqrt(len(col))
        means.append(m); cis.append(ci)
        ax.bar(X_POS[xi], m, width=0.35,
               color=BAR_COLOR[key],
               alpha=0.55, zorder=2, edgecolor="black", linewidth=0.5)
        ax.errorbar(X_POS[xi], m, yerr=ci,
                    fmt="none", color="black",
                    capsize=3, linewidth=0.6, zorder=5)

    # ── Significance brackets ──────────────────────────────────────────────────
    ymax   = max(m + ci for m, ci in zip(means, cis))
    yrange = ymax - min(means)
    h_tick = yrange * 0.025
    h_step = yrange * 0.18
    y_base = ymax + yrange * 0.12
    ax.set_ylim(0, y_base + 2.5 * h_step)

    for x1, x2, level, p in brackets:
        fs = 7.5 if (x2 - x1) >= 1.5 else 8.0
        sig_bracket(ax, x1, x2, y_base + level * h_step, h_tick,
                    p_label(p), fontsize=fs)

    ax.set_xticks(X_POS)
    ax.set_xticklabels([x_labels[x] for x in X_POS], fontsize=9)
    ax.set_xlim(0.5, 3.7)
    ax.set_ylabel("Mean Task Duration (s)", fontsize=10)
    ax.set_title("Reversing", fontsize=12, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(axis="y", alpha=0.4, color="#cccccc", linewidth=0.5)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)

    fig.suptitle("Task duration — CMS vs Mirror  (N=10, mean ± 95% CI)",
                 fontsize=11, fontweight="bold", y=1.02)

    out_path = os.path.join(OUT_DIR, "GROUP_task_duration_reversing_only.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    print("Collecting durations...")
    df = collect_durations()
    print(f"  {len(df)} records collected")
    plot_durations(df)
    print("\nDone.")
