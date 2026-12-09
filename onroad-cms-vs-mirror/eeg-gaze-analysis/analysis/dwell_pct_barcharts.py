"""
Dwell time % bar charts — Driving and Reversing sections.

For each AOI: mean ± SD across TP1-10, per condition (CMS D1/D2, Mirror D1/D2).
Mirror AOIs use gap-fill (75ms) + glance threshold (100ms).
All other named AOIs use raw sample proportions.
No AoI = remainder (100% - all named AOIs).

Outputs:
  All TPs (100ms)/dwell_pct_driving_v2.png   — broken y-axis (No AoI separated)
  All TPs (100ms)/dwell_pct_reversing_v2.png — single panel
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from scipy import stats as _stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs (100ms)")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIN_MS      = 100
GAP_MS      = 75
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]
CONDITIONS  = [("CMS","1"), ("CMS","2"), ("Mirror","1"), ("Mirror","2")]
COND_NAMES  = {("CMS","1"): "CMS D1", ("CMS","2"): "CMS D2",
               ("Mirror","1"): "Mirror D1", ("Mirror","2"): "Mirror D2"}
COND_ORDER  = ["CMS D1", "CMS D2", "Mirror D1", "Mirror D2"]
COLORS      = {"CMS D1": "#F48FB1", "CMS D2": "#E91E63",
               "Mirror D1": "#FFAB40", "Mirror D2": "#E65100"}


# ── Helpers ───────────────────────────────────────────────────────────────────
def section_mask(df, start_marker, end_marker):
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains(start_marker, na=False)]
    e  = df[em.str.contains(end_marker,   na=False)]
    if len(s) == 0 or len(e) == 0:
        return pd.Series(False, index=df.index)
    return ((df["Timestamp"] >= s["Timestamp"].iloc[0]) &
            (df["Timestamp"] <= e["Timestamp"].iloc[0]))


def fill_gaps(aoi_vals, ts_vals, max_gap=GAP_MS):
    vals = np.array(aoi_vals, dtype=object)
    ts   = np.asarray(ts_vals, dtype=float)
    n    = len(vals); i = 0
    while i < n:
        if pd.isna(vals[i]) or str(vals[i]).strip().lower() in ("no aoi", ""):
            j = i + 1
            while j < n and (pd.isna(vals[j]) or
                             str(vals[j]).strip().lower() in ("no aoi", "")):
                j += 1
            gap_dur = ts[min(j, n-1)] - ts[i]
            prev_v  = str(vals[i-1]).strip() if i > 0 else ""
            next_v  = str(vals[j]).strip()   if j < n else ""
            if gap_dur <= max_gap and prev_v == next_v and prev_v in MIRROR_VALS:
                vals[i:j] = prev_v
            i = j
        else:
            i += 1
    return vals


def mirror_dwell_ms(filled_aoi, ts_vals):
    """Sum of mirror glance durations >= MIN_MS after gap fill."""
    vals = np.asarray(filled_aoi, dtype=object)
    ts   = np.asarray(ts_vals, dtype=float)
    n    = len(vals)
    if n < 2:
        return {}
    chg    = np.empty(n, bool); chg[0] = True
    for k in range(1, n):
        chg[k] = str(vals[k]).strip() != str(vals[k-1]).strip()
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:]-1, [n-1]])
    totals = {}
    for f, l in zip(fi, li):
        lbl = str(vals[f]).strip()
        if lbl not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= MIN_MS:
            totals[lbl] = totals.get(lbl, 0.0) + dur
    return totals


def raw_aoi_pct(raw_aoi, total_samples):
    """Sample proportion for each non-mirror named AOI."""
    vals = np.array(raw_aoi, dtype=object)
    pcts = {}
    for v in vals:
        lbl = str(v).strip() if not pd.isna(v) else "No AoI"
        if lbl in MIRROR_VALS or lbl.lower() in ("no aoi", ""):
            continue
        pcts[lbl] = pcts.get(lbl, 0) + 1
    return {k: 100.0 * c / total_samples for k, c in pcts.items()}


# ── Compute per-TP dwell % for each section ───────────────────────────────────
def compute_section(start_mk, end_mk):
    """
    Returns dict: aoi -> condition -> [tp1_pct, tp2_pct, ..., tp10_pct]
    """
    # collect all AOIs seen across all files for consistent ordering
    all_data = {}   # (tp, cname) -> {aoi: pct}

    for tp in TP_LABELS:
        for ck in CONDITIONS:
            cond, drv = ck
            cname = COND_NAMES[ck]
            fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
            if not os.path.exists(fpath):
                all_data[(tp, cname)] = None
                continue
            df   = pd.read_csv(fpath, low_memory=False)
            mask = section_mask(df, start_mk, end_mk)
            if not mask.any():
                all_data[(tp, cname)] = None
                continue
            df_s   = df.loc[mask].reset_index(drop=True)
            raw    = df_s[AOI_COL].values
            ts     = df_s["Timestamp"].values.astype(float)
            total_ms  = ts[-1] - ts[0]
            n_samples = len(raw)

            # Mirror dwell (gap fill + threshold)
            filled = fill_gaps(raw, ts)
            mir_ms = mirror_dwell_ms(filled, ts)
            aoi_pcts = {k: 100.0 * v / total_ms for k, v in mir_ms.items()}

            # Non-mirror named AOI (raw samples)
            other = raw_aoi_pct(raw, n_samples)
            aoi_pcts.update(other)

            # No AoI = remainder
            aoi_pcts["No AoI"] = max(0.0, 100.0 - sum(aoi_pcts.values()))
            all_data[(tp, cname)] = aoi_pcts

    # Build AOI list — union across all files, sorted by overall mean descending
    aoi_set = set()
    for v in all_data.values():
        if v:
            aoi_set.update(v.keys())
    aoi_set.discard("No AoI")

    # mean across all TPs and conditions for sorting
    def global_mean(aoi):
        vals = [d[aoi] for d in all_data.values()
                if d and aoi in d]
        return np.mean(vals) if vals else 0.0

    aoi_order = sorted(aoi_set, key=global_mean, reverse=True)
    # include No AoI sorted by its own mean (may land first or last depending on section)
    all_aoi = ["No AoI"] + aoi_order
    all_aoi_sorted = sorted(all_aoi, key=global_mean, reverse=True)
    aoi_order = all_aoi_sorted

    # Build result: aoi -> cname -> [pct_tp1..tp10]
    result = {aoi: {cn: [] for cn in COND_ORDER} for aoi in aoi_order}
    for tp in TP_LABELS:
        for cname in COND_ORDER:
            d = all_data.get((tp, cname))
            for aoi in aoi_order:
                val = d[aoi] if (d and aoi in d) else 0.0
                result[aoi][cname].append(val)
    return aoi_order, result


# ── Plot helper ───────────────────────────────────────────────────────────────
_T95 = _stats.t.ppf(0.975, df=9)   # 2.262 for n=10, df=9


def grouped_bars(ax, aoi_list, data, title, ylabel="% of section time",
                 pct_fmt=True, ylim=None):
    n_aoi   = len(aoi_list)
    n_cond  = len(COND_ORDER)
    width   = 0.18
    x       = np.arange(n_aoi)
    offsets = np.linspace(-(n_cond - 1) / 2, (n_cond - 1) / 2, n_cond) * width
    y_cap   = ylim[1] if ylim else None   # axis ceiling for clipped bars

    all_label_tops = []   # track highest label y for auto-top padding

    for i, cname in enumerate(COND_ORDER):
        vals  = [np.array(data[aoi][cname]) for aoi in aoi_list]
        means = [np.mean(v) for v in vals]
        cis   = [_T95 * np.std(v, ddof=1) / np.sqrt(len(v)) for v in vals]

        ax.bar(x + offsets[i], means, width,
               color=COLORS[cname], alpha=0.85,
               label=cname, zorder=3)

        # Clip lower CI whisker at 0
        lo_err = [min(m, ci) for m, ci in zip(means, cis)]
        ax.errorbar(x + offsets[i], means, yerr=[lo_err, cis],
                    fmt="none", color="black", capsize=3,
                    linewidth=1.0, alpha=0.45, zorder=4)

        # Value labels
        for xi, (mean, ci) in enumerate(zip(means, cis)):
            if mean < 0.01:
                continue
            bx  = x[xi] + offsets[i]
            lbl = f"{mean:.0f}%" if mean >= 10 else f"{mean:.1f}%"
            if y_cap and mean > y_cap:
                # Bar is clipped — label just above the cut line, same style as other bars
                ax.text(bx, y_cap, lbl,
                        ha="center", va="bottom", fontsize=6.5,
                        color="black", zorder=6, clip_on=False)
            else:
                # Label just above the bar top
                all_label_tops.append(mean + ci + 0.5)  # CI still tracked for ylim
                ax.text(bx, mean, lbl,
                        ha="center", va="bottom", fontsize=6.5,
                        color="black", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(aoi_list, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)

    if ylim:
        ax.set_ylim(*ylim)
    else:
        # Auto-top: leave room above the highest label
        top = max(all_label_tops) * 1.10 if all_label_tops else 100
        ax.set_ylim(bottom=0, top=top)

    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if pct_fmt:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100, decimals=0))
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)


# ══════════════════════════════════════════════════════════════════════════════
# REVERSING — single panel
# ══════════════════════════════════════════════════════════════════════════════
print("Computing reversing section…")
aoi_rev_all, data_rev = compute_section("START_REVERSE", "END_REVERSE")
# Fully sorted by global mean dwell descending (No AoI included in sort)
aoi_rev = aoi_rev_all

fig_r, ax_r = plt.subplots(figsize=(14, 6))
fig_r.suptitle(
    "Dwell time per AOI — Reversing section\n"
    f"Gap-fill ≤ {GAP_MS} ms  |  Glance threshold ≥ {MIN_MS} ms"
    f"  |  Mean ± 95% CI  |  TP1–10",
    fontsize=11, y=0.98
)
grouped_bars(ax_r, aoi_rev, data_rev, title="", ylabel="% of reversing time")

legend_handles = [mpatches.Patch(facecolor=COLORS[cn], label=cn, alpha=0.85)
                  for cn in COND_ORDER]
ax_r.legend(handles=legend_handles, loc="upper right",
            ncol=1, fontsize=9, frameon=True, framealpha=0.8)

plt.tight_layout()
out_r = os.path.join(out_dir, "dwell_pct_reversing_v2.png")
fig_r.savefig(out_r, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_r}")


# ══════════════════════════════════════════════════════════════════════════════
# DRIVING — single panel, all AOIs ordered by mean dwell descending
# ══════════════════════════════════════════════════════════════════════════════
print("Computing driving section…")
aoi_drv, data_drv = compute_section("START_DRIVE", "END_DRIVE")

fig_d, ax_d = plt.subplots(figsize=(14, 6))
fig_d.suptitle(
    "Dwell time per AOI — Driving section\n"
    f"Gap-fill ≤ {GAP_MS} ms  |  Glance threshold ≥ {MIN_MS} ms"
    f"  |  Mean ± 95% CI  |  TP1–10",
    fontsize=11, y=0.98
)
grouped_bars(ax_d, aoi_drv, data_drv, title="", ylabel="% of driving time",
             ylim=(0, 8))

legend_handles = [mpatches.Patch(facecolor=COLORS[cn], label=cn, alpha=0.85)
                  for cn in COND_ORDER]
ax_d.legend(handles=legend_handles, loc="upper right",
            ncol=1, fontsize=9, frameon=True, framealpha=0.8)

plt.tight_layout()
out_d = os.path.join(out_dir, "dwell_pct_driving_v2.png")
fig_d.savefig(out_d, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out_d}")
