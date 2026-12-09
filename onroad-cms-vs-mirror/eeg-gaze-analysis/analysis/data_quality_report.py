"""
Data quality report — driving + reversing sections (TP1-10).

Checks (with 75 ms gap-fill + 100 ms minimum glance threshold applied):
  1. Tracking coverage   : % of section samples that are NOT 'No AoI'
  2. Glance count        : number of valid mirror glances per condition
  3. Extreme glances     : individual glances > 2 000 ms (potential tracker freeze)
  4. Duration distribution: histogram across all glances to guide a max-cap choice

Outputs (saved to All TPs/Quality/):
  quality_heatmaps.png    — 2×2 grid: coverage + count heatmaps for each section
  duration_dist.png       — histogram of all glance durations (driving & reversing)
  quality_report.csv      — full per-condition metrics table
  extreme_glances.csv     — individual glances longer than EXTREME_MS
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ────────────────────────────────────────────────────────────────────
base_dir   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
merged_dir = os.path.join(base_dir, "merged")
out_dir    = os.path.join(base_dir, "All TPs", "Quality")
os.makedirs(out_dir, exist_ok=True)

AOI_COL     = "ET_IntersectionObjectIndex"
MIRROR_VALS = {"Left (class 2)", "Right (class 2)",
               "Left (class 4)", "Right (class 4)"}
BAR_KEYS    = [("CMS", "1"), ("CMS", "2"), ("Mirror", "1"), ("Mirror", "2")]
COL_LABELS  = ["CMS D1", "CMS D2", "Mirror D1", "Mirror D2"]
TP_LABELS   = [f"TP{i}" for i in range(1, 11)]

MIN_GAZE_MS  = 100    # minimum glance duration threshold
GAP_FILL_MS  = 75     # No-AoI gap-fill window
EXTREME_MS   = 2000   # flag individual glances longer than this
MIN_COUNT    = 3      # flag conditions with fewer glances than this


# ── Helpers ──────────────────────────────────────────────────────────────────

def fill_short_gaps(aoi_vals, timestamps, max_gap_ms=GAP_FILL_MS):
    """Bridge 'No AoI'/NaN runs ≤ max_gap_ms flanked by the same mirror AOI."""
    vals = np.array(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    i    = 0
    while i < n:
        if pd.isna(vals[i]) or str(vals[i]).strip() == "No AoI":
            j = i + 1
            while j < n and (pd.isna(vals[j]) or str(vals[j]).strip() == "No AoI"):
                j += 1
            gap_dur = ts[j - 1] - ts[i]
            prev_v  = str(vals[i - 1]).strip() if i > 0 else ""
            next_v  = str(vals[j]).strip()     if j < n else ""
            if gap_dur <= max_gap_ms and prev_v in MIRROR_VALS and next_v == prev_v:
                vals[i:j] = prev_v
            i = j
        else:
            i += 1
    return vals


def section_mask_dur(df, start_str, end_str, fallback_all=False):
    """Return (boolean mask, duration_min) for the requested section."""
    em = df["EventMarker"].astype(str)
    s  = df[em.str.contains(start_str, na=False)]
    e  = df[em.str.contains(end_str,   na=False)]
    if len(s) == 0 or len(e) == 0:
        mask = pd.Series(fallback_all, index=df.index)
        return mask, 0.0
    mask = (df["Timestamp"] >= s["Timestamp"].iloc[0]) & \
           (df["Timestamp"] <= e["Timestamp"].iloc[0])
    dur  = (e["Timestamp"].iloc[0] - s["Timestamp"].iloc[0]) / 60000.0
    return mask, dur


def coverage_pct(aoi_vals):
    """% of samples assigned to any AOI (not 'No AoI' / NaN)."""
    n = len(aoi_vals)
    if n == 0:
        return np.nan
    valid = sum(1 for v in aoi_vals
                if not (pd.isna(v) or str(v).strip() == "No AoI"))
    return 100.0 * valid / n


def get_glances(aoi_vals, timestamps):
    """Return list of durations (ms) for mirror glances ≥ MIN_GAZE_MS."""
    vals = np.asarray(aoi_vals, dtype=object)
    ts   = np.asarray(timestamps, dtype=float)
    n    = len(vals)
    if n == 0:
        return []
    chg = np.empty(n, dtype=bool); chg[0] = True
    for k in range(1, n): chg[k] = vals[k] != vals[k - 1]
    run_id = np.cumsum(chg)
    _, fi  = np.unique(run_id, return_index=True)
    li     = np.concatenate([fi[1:] - 1, [n - 1]])
    durs   = []
    for f, l in zip(fi, li):
        v = vals[f]
        if pd.isna(v) or str(v).strip() not in MIRROR_VALS:
            continue
        dur = ts[l] - ts[f]
        if dur >= MIN_GAZE_MS:
            durs.append(dur)
    return durs


# ── Load + compute metrics for both sections ─────────────────────────────────

sections = {
    "Driving":   ("START_DRIVE",   "END_DRIVE",   True),   # fallback=True: whole file if no markers
    "Reversing": ("START_REVERSE", "END_REVERSE",  False),  # fallback=False: skip if no markers
}

report_rows   = []   # one row per TP × condition × section
extreme_rows  = []   # one row per extreme glance

# duration lists for histogram
all_durs = {"Driving": [], "Reversing": []}

print("Loading and computing quality metrics...")
for tp in TP_LABELS:
    for cond, drv in BAR_KEYS:
        fpath = os.path.join(merged_dir, f"{tp}_{cond}_drive{drv}.csv")
        if not os.path.exists(fpath):
            for sec in sections:
                report_rows.append({
                    "TP": tp, "Condition": cond, "Drive": drv, "Section": sec,
                    "N_samples": 0, "N_valid": 0, "Coverage_pct": np.nan,
                    "N_glances": 0, "Max_glance_ms": np.nan,
                    "Has_extreme": False, "Low_count": True,
                })
            continue

        df = pd.read_csv(fpath, low_memory=False)

        for sec, (start_str, end_str, fallback) in sections.items():
            mask, dur_min = section_mask_dur(df, start_str, end_str,
                                             fallback_all=fallback)
            df_s = df.loc[mask].reset_index(drop=True)

            if len(df_s) == 0:
                report_rows.append({
                    "TP": tp, "Condition": cond, "Drive": drv, "Section": sec,
                    "N_samples": 0, "N_valid": 0, "Coverage_pct": np.nan,
                    "N_glances": 0, "Max_glance_ms": np.nan,
                    "Has_extreme": False, "Low_count": True,
                })
                continue

            aoi_raw  = df_s[AOI_COL].values
            ts_raw   = df_s["Timestamp"].values.astype(float)
            aoi_fill = fill_short_gaps(aoi_raw, ts_raw)

            # Coverage on RAW signal (before gap-fill, to see true tracker quality)
            cov = coverage_pct(aoi_raw)
            n_valid = sum(1 for v in aoi_raw
                          if not (pd.isna(v) or str(v).strip() == "No AoI"))

            # Glances on gap-filled signal
            durs = get_glances(aoi_fill, ts_raw)
            n_gl = len(durs)
            max_d = max(durs) if durs else np.nan

            # Extreme glances
            has_ext = False
            for gi, d in enumerate(durs):
                if d > EXTREME_MS:
                    has_ext = True
                    extreme_rows.append({
                        "TP": tp, "Condition": cond, "Drive": drv,
                        "Section": sec, "Glance_index": gi + 1,
                        "Duration_ms": round(d, 1),
                    })

            all_durs[sec].extend(durs)

            report_rows.append({
                "TP": tp, "Condition": cond, "Drive": drv, "Section": sec,
                "Duration_min": round(dur_min, 3),
                "N_samples": len(df_s),
                "N_valid": n_valid,
                "Coverage_pct": round(cov, 1),
                "N_glances": n_gl,
                "Max_glance_ms": round(max_d, 1) if not np.isnan(max_d) else np.nan,
                "Has_extreme": has_ext,
                "Low_count": n_gl < MIN_COUNT,
            })

    print(f"  {tp} done")

df_report  = pd.DataFrame(report_rows)
df_extreme = pd.DataFrame(extreme_rows)

# ── Save CSVs ────────────────────────────────────────────────────────────────
csv_path = os.path.join(out_dir, "quality_report.csv")
df_report.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

ext_path = os.path.join(out_dir, "extreme_glances.csv")
df_extreme.to_csv(ext_path, index=False)
print(f"Saved: {ext_path}")


# ── Console summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print(f"  Min glance threshold : {MIN_GAZE_MS} ms")
print(f"  Gap fill             : {GAP_FILL_MS} ms")
print(f"  Extreme glance flag  : > {EXTREME_MS} ms")
print(f"  Low count flag       : < {MIN_COUNT} glances")
print("=" * 62)

for sec in ["Driving", "Reversing"]:
    df_s = df_report[df_report["Section"] == sec]
    print(f"\n-- {sec} section " + "-" * 44)
    low_cov  = df_s[df_s["Coverage_pct"] < 50]
    low_cnt  = df_s[df_s["Low_count"] == True]
    ext      = df_s[df_s["Has_extreme"] == True]
    print(f"  Coverage < 50%  : {len(low_cov)} condition(s)")
    if len(low_cov):
        for _, r in low_cov.iterrows():
            print(f"    {r.TP} {r.Condition} D{r.Drive}  ->{r.Coverage_pct:.1f}%")
    print(f"  Glance count < {MIN_COUNT}: {len(low_cnt)} condition(s)")
    if len(low_cnt):
        for _, r in low_cnt.iterrows():
            print(f"    {r.TP} {r.Condition} D{r.Drive}  ->n={int(r.N_glances)}")
    print(f"  Extreme glances : {len(ext)} condition(s) flagged")
    if len(ext):
        for _, r in ext.iterrows():
            print(f"    {r.TP} {r.Condition} D{r.Drive}  ->max={r.Max_glance_ms:.0f} ms")

if len(df_extreme):
    print(f"\n-- All extreme glances (> {EXTREME_MS} ms) " + "-" * 20)
    print(df_extreme.to_string(index=False))

for sec in ["Driving", "Reversing"]:
    durs = all_durs[sec]
    if durs:
        arr = np.array(durs)
        for cap in [2000, 2500, 3000]:
            pct_lost = 100 * np.mean(arr > cap)
            print(f"\n  {sec}: cap at {cap} ms would exclude "
                  f"{pct_lost:.1f}% of glances "
                  f"({int(np.sum(arr > cap))} / {len(arr)})")

print()


# ── Figure 1 — Coverage + count heatmaps ─────────────────────────────────────

def heatmap(ax, matrix, row_labels, col_labels, title, cmap, vmin, vmax,
            fmt="{:.0f}", flag_low=None, flag_high=None,
            flag_color_low="red", flag_color_high="none",
            cbar_label=""):
    """Draw an annotated heatmap on ax."""
    im = ax.imshow(matrix, aspect="auto", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, fontsize=8)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            v = matrix[r, c]
            if np.isnan(v):
                txt = "—"
                col = "#888888"
            else:
                txt = fmt.format(v)
                # text colour: white on dark cells, black on light
                norm = (v - vmin) / max(vmax - vmin, 1)
                col  = "white" if norm > 0.6 else "black"
            ax.text(c, r, txt, ha="center", va="center",
                    fontsize=7.5, color=col, fontweight="bold")
            # flag low values with red cell border
            if flag_low is not None and not np.isnan(v) and v < flag_low:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                           fill=False, edgecolor=flag_color_low,
                                           linewidth=2.5, zorder=5))
    plt.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)


fig1, axes1 = plt.subplots(2, 2, figsize=(18, 12))
fig1.suptitle(
    f"Data quality — coverage & glance count per TP × condition\n"
    f"(75 ms gap-fill applied for counts  |  min glance = {MIN_GAZE_MS} ms)",
    fontsize=13, y=1.01
)

for row_idx, sec in enumerate(["Driving", "Reversing"]):
    df_s = df_report[df_report["Section"] == sec]

    cov_mat   = np.full((10, 4), np.nan)
    count_mat = np.full((10, 4), np.nan)

    for ti, tp in enumerate(TP_LABELS):
        for ci, (cond, drv) in enumerate(BAR_KEYS):
            r = df_s[(df_s["TP"] == tp) &
                     (df_s["Condition"] == cond) &
                     (df_s["Drive"] == drv)]
            if len(r):
                cov_mat[ti, ci]   = r["Coverage_pct"].values[0]
                count_mat[ti, ci] = r["N_glances"].values[0]

    heatmap(axes1[row_idx][0], cov_mat, TP_LABELS, COL_LABELS,
            f"{sec} — tracking coverage (%)",
            cmap="RdYlGn", vmin=0, vmax=100,
            fmt="{:.0f}%", flag_low=50,
            cbar_label="Coverage (%)")

    heatmap(axes1[row_idx][1], count_mat, TP_LABELS, COL_LABELS,
            f"{sec} — glance count (n ≥ {MIN_GAZE_MS} ms)",
            cmap="Blues", vmin=0, vmax=np.nanmax(count_mat) if not np.all(np.isnan(count_mat)) else 1,
            fmt="{:.0f}", flag_low=MIN_COUNT,
            cbar_label="Glance count")

# Red border legend
red_patch  = Patch(facecolor="none", edgecolor="red",   linewidth=2, label="Below threshold (flagged)")
plt.tight_layout()
fig1.subplots_adjust(bottom=0.07)
fig1.legend(handles=[red_patch], loc="lower center", ncol=1,
            fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.01))

out1 = os.path.join(out_dir, "quality_heatmaps.png")
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")


# ── Figure 2 — Glance duration distribution ──────────────────────────────────

CAP_CANDIDATES = [2000, 2500, 3000]
CAP_COLORS     = ["#E53935", "#FB8C00", "#43A047"]

fig2, axes2 = plt.subplots(1, 2, figsize=(18, 6))
fig2.suptitle(
    "Glance duration distribution — all participants & conditions\n"
    "(75 ms gap-fill + 100 ms min threshold applied)",
    fontsize=13, y=1.02
)

for ax, sec in zip(axes2, ["Driving", "Reversing"]):
    durs = np.array(all_durs[sec])
    if len(durs) == 0:
        ax.set_title(f"{sec} — no data")
        continue

    # Histogram up to 4000 ms with 50 ms bins
    bins = np.arange(0, 4050, 50)
    counts, edges = np.histogram(durs, bins=bins)
    ax.bar(edges[:-1], counts, width=50, color="#5C6BC0",
           alpha=0.75, edgecolor="white", linewidth=0.4)

    # Cap candidate lines
    for cap, col in zip(CAP_CANDIDATES, CAP_COLORS):
        n_exc = int(np.sum(durs > cap))
        pct   = 100 * n_exc / len(durs)
        ax.axvline(cap, color=col, lw=1.8, linestyle="--",
                   label=f"Cap {cap} ms  → excludes {n_exc} glances ({pct:.1f}%)")

    ax.set_xlim(0, 4000)
    ax.set_xlabel("Glance duration (ms)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(f"{sec}  (n = {len(durs)} glances total)", fontsize=11,
                 fontweight="bold")
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, framealpha=0.9)

    # Inset: zoomed tail (2000–4000 ms) to see extreme events clearly
    axins = ax.inset_axes([0.45, 0.35, 0.52, 0.55])
    bins_tail = np.arange(2000, 4050, 50)
    counts_tail, _ = np.histogram(durs, bins=bins_tail)
    axins.bar(bins_tail[:-1], counts_tail, width=50, color="#5C6BC0",
              alpha=0.75, edgecolor="white", linewidth=0.4)
    for cap, col in zip(CAP_CANDIDATES, CAP_COLORS):
        axins.axvline(cap, color=col, lw=1.5, linestyle="--")
    axins.set_xlim(2000, 4000)
    axins.set_title("Tail (2–4 s)", fontsize=7.5)
    axins.tick_params(labelsize=6.5)
    axins.yaxis.grid(True, alpha=0.25, linestyle="--")
    axins.set_axisbelow(True)

plt.tight_layout()
out2 = os.path.join(out_dir, "duration_dist.png")
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")

print("\nQuality report complete.")
