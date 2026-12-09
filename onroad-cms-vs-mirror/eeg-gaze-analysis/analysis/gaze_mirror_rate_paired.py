"""
Paired dot plot — mirror glance rate (glances per minute) CMS vs Mirror.
Drive section only (START_DRIVE -> END_DRIVE), D1+D2 pooled per condition.
One dot per participant (TP1-10), connected by a line.
Glance = consecutive run on ET_IntersectionObjectIndex >= 50 ms, mirror AOI only.
Statistical test: Wilcoxon signed-rank (paired, non-parametric).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_GAZE_MS = 50
MIRROR_VALS = {"Left (class 2)", "Right (class 2)", "Left (class 4)", "Right (class 4)"}

CONDITIONS = ["CMS", "Mirror"]
DRIVES     = ["1", "2"]
TP_LABELS  = [f"TP{i}" for i in range(1, 11)]

COLOR_CMS    = "#E91E63"   # deep pink
COLOR_MIRROR = "#E65100"   # deep orange
COLOR_MEAN   = "#212121"   # near-black for mean line


# ── Helpers ───────────────────────────────────────────────────────────────

def drive_duration_min(df):
    """Return drive section duration in minutes."""
    em   = df["EventMarker"].astype(str)
    s    = df[em.str.contains("START_DRIVE", na=False)]
    e    = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return 0.0
    return (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 1000.0 / 60.0


def drive_section_mask(df):
    em   = df["EventMarker"].astype(str)
    s    = df[em.str.contains("START_DRIVE", na=False)]
    e    = df[em.str.contains("END_DRIVE",   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(True, index=df.index)
    return (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])


def count_mirror_glances(aoi_vals, timestamps, min_ms=MIN_GAZE_MS):
    """Count consecutive runs on mirror AOI >= min_ms."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return 0
    changes    = np.empty(n, dtype=bool)
    changes[0] = True
    for k in range(1, n):
        changes[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(changes)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    count  = 0
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        if ts[l] - ts[f] >= min_ms:
            count += 1
    return count


# ── Accumulate glances and duration per TP × condition ────────────────────

rates = {cond: [] for cond in CONDITIONS}   # rates[cond][tp_idx] = glances/min

for tp in TP_LABELS:
    for cond in CONDITIONS:
        total_glances  = 0
        total_duration = 0.0
        for drv in DRIVES:
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                print(f"  WARNING: missing {os.path.basename(fpath)}")
                continue
            df       = pd.read_csv(fpath, low_memory=False)
            dur      = drive_duration_min(df)
            mask     = drive_section_mask(df)
            df_drive = df.loc[mask].reset_index(drop=True)
            ng       = count_mirror_glances(df_drive[AOI_COL].values,
                                            df_drive["Timestamp"].values)
            total_glances  += ng
            total_duration += dur

        rate = total_glances / total_duration if total_duration > 0 else 0.0
        rates[cond].append(rate)
        print(f"  {tp} {cond}: {total_glances} glances / {total_duration:.1f} min = {rate:.2f} gl/min")

cms_rates    = np.array(rates["CMS"])
mirror_rates = np.array(rates["Mirror"])

# ── Statistical test ───────────────────────────────────────────────────────

stat, p_val = stats.wilcoxon(cms_rates, mirror_rates, alternative="two-sided")
print(f"\nWilcoxon signed-rank: W={stat:.1f}, p={p_val:.4f}")

mean_cms    = np.mean(cms_rates)
mean_mirror = np.mean(mirror_rates)
se_cms      = np.std(cms_rates,    ddof=1) / np.sqrt(len(cms_rates))
se_mirror   = np.std(mirror_rates, ddof=1) / np.sqrt(len(mirror_rates))


# ── Plot ───────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(5, 6))

x_cms    = 0
x_mirror = 1
jitter   = 0.06   # slight horizontal spread so overlapping dots are visible

np.random.seed(42)
jit = (np.random.rand(len(TP_LABELS)) - 0.5) * jitter

# Connecting lines per TP
for i, tp in enumerate(TP_LABELS):
    color = "#aaaaaa"
    lw    = 1.0
    # Highlight direction: thicker if CMS > Mirror
    ax.plot([x_cms + jit[i], x_mirror + jit[i]],
            [cms_rates[i], mirror_rates[i]],
            color=color, lw=lw, zorder=1, alpha=0.7)

# Individual dots
for i, tp in enumerate(TP_LABELS):
    ax.scatter(x_cms    + jit[i], cms_rates[i],
               color=COLOR_CMS,    s=55, zorder=3, edgecolors="white", linewidths=0.5)
    ax.scatter(x_mirror + jit[i], mirror_rates[i],
               color=COLOR_MIRROR, s=55, zorder=3, edgecolors="white", linewidths=0.5)
    # TP label next to mirror dot (right side)
    ax.text(x_mirror + jit[i] + 0.07, mirror_rates[i], tp,
            va="center", fontsize=6.5, color="#555555")

# Mean ± SE bars
for x, mean, se, color in [
    (x_cms,    mean_cms,    se_cms,    COLOR_CMS),
    (x_mirror, mean_mirror, se_mirror, COLOR_MIRROR),
]:
    ax.errorbar(x, mean, yerr=se, fmt="D", color=color,
                markersize=9, markeredgecolor="white", markeredgewidth=1,
                capsize=5, capthick=2, elinewidth=2, zorder=5,
                label=f"Mean ± SE")

# Mean connecting line
ax.plot([x_cms, x_mirror], [mean_cms, mean_mirror],
        color=COLOR_MEAN, lw=2.5, zorder=4, linestyle="--")

# P-value annotation
y_max = max(cms_rates.max(), mirror_rates.max())
y_bracket = y_max * 1.08
ax.annotate("", xy=(x_mirror, y_bracket), xytext=(x_cms, y_bracket),
            arrowprops=dict(arrowstyle="-", color="#333333", lw=1.2))
ax.plot([x_cms,    x_cms],    [y_max * 1.04, y_bracket], color="#333333", lw=1.2)
ax.plot([x_mirror, x_mirror], [y_max * 1.04, y_bracket], color="#333333", lw=1.2)

p_label = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
sig_str = " *" if p_val < 0.05 else " n.s."
ax.text((x_cms + x_mirror) / 2, y_bracket + y_max * 0.02,
        p_label + sig_str, ha="center", va="bottom", fontsize=9,
        fontweight="bold" if p_val < 0.05 else "normal",
        color="#111111" if p_val < 0.05 else "#777777")

# Decorations
ax.set_xticks([x_cms, x_mirror])
ax.set_xticklabels(["CMS", "Optical mirror"], fontsize=11)
ax.set_xlim(-0.4, 1.6)
ax.set_ylabel("Mirror glance rate (glances / min)", fontsize=11)
ax.set_title("Mirror usage — CMS vs Optical mirror\n"
             "TP1–10, Drive section, D1+D2 pooled  |  min 50 ms",
             fontsize=11, pad=10)
ax.yaxis.grid(True, alpha=0.3, linestyle="--")
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Legend
cms_dot    = mlines.Line2D([], [], color=COLOR_CMS,    marker="o", linestyle="None",
                           markersize=7, label="CMS")
mirror_dot = mlines.Line2D([], [], color=COLOR_MIRROR, marker="o", linestyle="None",
                           markersize=7, label="Optical mirror")
mean_mark  = mlines.Line2D([], [], color=COLOR_MEAN,   marker="D", linestyle="--",
                           markersize=7, label="Mean ± SE")
ax.legend(handles=[cms_dot, mirror_dot, mean_mark],
          fontsize=8, loc="upper right", framealpha=0.9)

plt.tight_layout()
out_path = os.path.join(out_dir, "mirror_glance_rate_paired.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved: {out_path}")
plt.close()
