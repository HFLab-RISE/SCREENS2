"""
Statistical Analysis: Glance Count & Dwell Time per AoI
Compares CMS vs Mirror conditions using:
  1. Wilcoxon signed-rank test (non-parametric, CMS vs Mirror collapsed)
  2. Paired t-test (parametric, CMS vs Mirror collapsed)
  3. Friedman test (non-parametric, all 4 groups: CMS D1/D2, Mirror D1/D2)
     with post-hoc pairwise Wilcoxon comparisons

Uses ET_EstimatedIntersection_ObjectIndex.
START_DRIVE / END_DRIVE markers read automatically from each CSV.
Skips TP100 (pilot data).
"""
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from scipy import stats
from itertools import combinations

base_dir = os.environ.get("CMS_STUDY_DIR", os.getcwd())

COL = "ET_EstimatedIntersection_ObjectIndex"
SAMPLE_RATE_HZ = 60.0
MIN_NAN_SAMPLES = 5

# -- AoI label mappings ------------------------------------------------------
aoi_labels_cms = {
    -1: "No AoI (-1)",
    1: "Left (class 2)", 2: "Left (class 4)", 3: "Instrument cluster",
    4: "SID", 5: "Buttons", 6: "Right (class 2)", 7: "Right (class 4)",
    8: "Class 5", 9: "Class 6",
}
# TP2 CMS has its own layout (no class 4 AoIs)
aoi_labels_cms_tp2 = {
    -1: "No AoI (-1)",
    1: "Left (class 2)", 2: "Instrument cluster", 3: "SID",
    4: "Buttons", 5: "Right (class 2)", 6: "Class 5", 7: "Class 6",
}
aoi_labels_mirror = {
    -1: "No AoI (-1)",
    1: "Instrument cluster", 2: "SID", 3: "Buttons",
    4: "Left (class 2)", 5: "Left (class 4)", 6: "Right (class 2)",
    7: "Right (class 4)", 8: "Class 5", 9: "Class 6",
}

aoi_order = [
    "Instrument cluster", "SID", "Buttons",
    "Left (class 2)", "Left (class 4)",
    "Right (class 2)", "Right (class 4)",
    "Class 5", "Class 6",
]


def count_glances_and_dwell(series, label_map):
    vals = series.values
    glances = {}
    dwell = {}
    prev = None
    nan_run = 0

    for v in vals:
        if pd.isna(v):
            nan_run += 1
            continue
        if nan_run > 0:
            if nan_run >= MIN_NAN_SAMPLES:
                glances["NaN (no data)"] = glances.get("NaN (no data)", 0) + 1
                dwell["NaN (no data)"] = dwell.get("NaN (no data)", 0) + nan_run
                prev = None
            nan_run = 0
        v_int = int(v)
        lbl = label_map.get(v_int, f"AoI {v_int}")
        dwell[lbl] = dwell.get(lbl, 0) + 1
        if v_int != prev:
            glances[lbl] = glances.get(lbl, 0) + 1
            prev = v_int

    if nan_run >= MIN_NAN_SAMPLES:
        glances["NaN (no data)"] = glances.get("NaN (no data)", 0) + 1
        dwell["NaN (no data)"] = dwell.get("NaN (no data)", 0) + nan_run

    return glances, dwell


def find_header_row(path):
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Row,"):
                return i
    return 29


def find_drive_markers(path, header_row):
    df = pd.read_csv(path, skiprows=header_row, low_memory=False,
                     usecols=["Timestamp", "Event Label"])
    start = None
    end = None
    for marker, target in [("START_DRIVE", "start"), ("END_DRIVE", "end")]:
        rows = df[df["Event Label"].astype(str).str.contains(marker, na=False)]
        if len(rows) > 0:
            ts_s = rows["Timestamp"].values[0] / 1000.0
            if target == "start":
                start = ts_s
            else:
                end = ts_s
    return start, end


# -- Auto-discover TP1-TP10 CSV files ----------------------------------------
drives = []

cms_dir = os.path.join(base_dir, "CMS")
for f in sorted(glob.glob(os.path.join(cms_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    if "TP100" in fname:
        continue
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    drives.append({
        "name": f"{tp} CMS D{drive_num}",
        "tp": tp, "condition": "CMS", "drive": drive_num, "path": f,
    })

mirror_dir = os.path.join(base_dir, "Optical")
for f in sorted(glob.glob(os.path.join(mirror_dir, "TP*drive*.csv"))):
    fname = os.path.basename(f)
    if "TP100" in fname:
        continue
    tp = fname.split("-")[0].split("_")[0]
    drive_num = "1" if "drive1" in fname.lower() else "2"
    drives.append({
        "name": f"{tp} Mirror D{drive_num}",
        "tp": tp, "condition": "Mirror", "drive": drive_num, "path": f,
    })

print(f"Found {len(drives)} CSV files (TP1-TP10, excluding TP100)")

# -- Process each file -------------------------------------------------------
glance_results = {}
dwell_results = {}
skipped = []

for d in drives:
    name = d["name"]
    path = d["path"]
    is_cms = d["condition"] == "CMS"
    tp = d["tp"]
    if is_cms and tp == "TP2":
        label_map = aoi_labels_cms_tp2
    elif is_cms:
        label_map = aoi_labels_cms
    else:
        label_map = aoi_labels_mirror

    print(f"\n--- {name} ---")
    print(f"  File: {os.path.basename(path)}")

    header_row = find_header_row(path)
    start_s, end_s = find_drive_markers(path, header_row)

    if start_s is None or end_s is None:
        print(f"  WARNING: Missing START_DRIVE ({start_s}) or END_DRIVE ({end_s}) - SKIPPING")
        skipped.append(name)
        continue

    print(f"  START_DRIVE: {start_s:.1f} s, END_DRIVE: {end_s:.1f} s "
          f"(duration: {end_s - start_s:.0f} s = {(end_s - start_s) / 60:.1f} min)")

    df_check = pd.read_csv(path, skiprows=header_row, nrows=1, low_memory=False)
    if COL not in df_check.columns:
        print(f"  WARNING: Column {COL} not found - SKIPPING")
        skipped.append(name)
        continue

    raw = pd.read_csv(path, skiprows=header_row, low_memory=False,
                      usecols=["Timestamp", COL])
    raw["ts_sec"] = raw["Timestamp"] / 1000.0
    raw = raw[(raw["ts_sec"] >= start_s) & (raw["ts_sec"] <= end_s)].copy()

    gc, dw = count_glances_and_dwell(raw[COL], label_map)
    glance_results[name] = gc
    dwell_results[name] = dw

    total_g = sum(gc.values())
    total_d = sum(dw.values()) / SAMPLE_RATE_HZ
    print(f"  Rows: {len(raw)}, Glances: {total_g}, Dwell: {total_d:.0f} s")

if skipped:
    print(f"\nSkipped: {skipped}")

# -- Aggregate per condition+drive --------------------------------------------
groups = ["CMS D1", "CMS D2", "Mirror D1", "Mirror D2"]
group_glances = {g: {} for g in groups}
group_dwell = {g: {} for g in groups}

for d in drives:
    name = d["name"]
    if name not in glance_results:
        continue
    tp = d["tp"]
    g = f"{d['condition']} D{d['drive']}"

    if tp not in group_glances[g]:
        group_glances[g][tp] = {lbl: 0 for lbl in aoi_order}
        group_dwell[g][tp] = {lbl: 0 for lbl in aoi_order}

    for lbl in aoi_order:
        group_glances[g][tp][lbl] += glance_results[name].get(lbl, 0)
        group_dwell[g][tp][lbl] += dwell_results[name].get(lbl, 0)

# Build arrays with TP tracking
glance_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
dwell_arrays = {g: {lbl: [] for lbl in aoi_order} for g in groups}
tp_labels = {g: [] for g in groups}

for g in groups:
    for tp in sorted(group_glances[g].keys(), key=lambda x: int(x.replace("TP", ""))):
        tp_labels[g].append(tp)
        counts = group_glances[g][tp]
        for lbl in aoi_order:
            glance_arrays[g][lbl].append(counts.get(lbl, 0))
        counts_d = group_dwell[g][tp]
        for lbl in aoi_order:
            dwell_arrays[g][lbl].append(counts_d.get(lbl, 0) / SAMPLE_RATE_HZ)


# ===========================================================================
# STATISTICAL TESTS
# ===========================================================================

N_AOI = len(aoi_order)
BONFERRONI = N_AOI  # correction factor


def sig_marker(p, bonferroni=True):
    """Return significance marker string."""
    if bonferroni:
        p_adj = min(p * BONFERRONI, 1.0)
    else:
        p_adj = p
    if p_adj < 0.001:
        return "***"
    elif p_adj < 0.01:
        return "**"
    elif p_adj < 0.05:
        return "*"
    return ""


def run_tests(data_arrays, metric_name):
    """Run all 3 tests on glance or dwell data. Returns results dict."""

    print(f"\n{'=' * 80}")
    print(f"  STATISTICAL ANALYSIS: {metric_name.upper()}")
    print(f"{'=' * 80}")

    # -- Build paired CMS vs Mirror arrays (collapsed D1+D2) --
    # Find TPs present in both CMS (D1 or D2) and Mirror (D1 or D2)
    cms_tps = set(tp_labels["CMS D1"]) | set(tp_labels["CMS D2"])
    mirror_tps = set(tp_labels["Mirror D1"]) | set(tp_labels["Mirror D2"])
    common_tps_cm = sorted(cms_tps & mirror_tps, key=lambda x: int(x.replace("TP", "")))

    # Find TPs present in ALL 4 groups (for Friedman)
    all4_tps = set(tp_labels["CMS D1"]) & set(tp_labels["CMS D2"]) & \
               set(tp_labels["Mirror D1"]) & set(tp_labels["Mirror D2"])
    common_tps_4 = sorted(all4_tps, key=lambda x: int(x.replace("TP", "")))

    print(f"\n  TPs for CMS vs Mirror (collapsed): {[tp.replace('TP','') for tp in common_tps_cm]} (n={len(common_tps_cm)})")
    print(f"  TPs for Friedman (all 4 groups):    {[tp.replace('TP','') for tp in common_tps_4]} (n={len(common_tps_4)})")

    results = {
        "wilcoxon": {},     # AoI → (statistic, p_raw)
        "ttest": {},        # AoI → (statistic, p_raw)
        "friedman": {},     # AoI → (statistic, p_raw)
        "posthoc": {},      # AoI → {pair: (statistic, p_raw)}
    }

    # Helper: get value for a TP in a group
    def get_val(group, tp, lbl):
        if tp in tp_labels[group]:
            idx = tp_labels[group].index(tp)
            return data_arrays[group][lbl][idx]
        return 0  # TP not in group = 0

    # -- Test 1 & 2: Wilcoxon & Paired t-test (CMS vs Mirror, collapsed) --
    print(f"\n  {'AoI':<25} | {'CMS mean':>10} {'Mirror mean':>12} | "
          f"{'Wilcoxon p':>11} {'Bonf.':>6} | {'t-test p':>11} {'Bonf.':>6}")
    print(f"  {'-' * 25}-+-{'-' * 10}-{'-' * 12}-+-{'-' * 11}-{'-' * 6}-+-{'-' * 11}-{'-' * 6}")

    for lbl in aoi_order:
        cms_vals = []
        mirror_vals = []
        for tp in common_tps_cm:
            cms_total = get_val("CMS D1", tp, lbl) + get_val("CMS D2", tp, lbl)
            mir_total = get_val("Mirror D1", tp, lbl) + get_val("Mirror D2", tp, lbl)
            cms_vals.append(cms_total)
            mirror_vals.append(mir_total)

        cms_arr = np.array(cms_vals)
        mir_arr = np.array(mirror_vals)
        cms_mean = np.mean(cms_arr)
        mir_mean = np.mean(mir_arr)

        # Wilcoxon
        try:
            if np.all(cms_arr == mir_arr):
                w_stat, w_p = 0, 1.0
            else:
                w_stat, w_p = stats.wilcoxon(cms_arr, mir_arr)
        except Exception:
            w_stat, w_p = np.nan, 1.0
        results["wilcoxon"][lbl] = (w_stat, w_p)

        # Paired t-test
        try:
            if np.all(cms_arr == mir_arr):
                t_stat, t_p = 0, 1.0
            else:
                t_stat, t_p = stats.ttest_rel(cms_arr, mir_arr)
        except Exception:
            t_stat, t_p = np.nan, 1.0
        results["ttest"][lbl] = (t_stat, t_p)

        w_sig = sig_marker(w_p)
        t_sig = sig_marker(t_p)
        w_bonf = min(w_p * BONFERRONI, 1.0)
        t_bonf = min(t_p * BONFERRONI, 1.0)

        print(f"  {lbl:<25} | {cms_mean:>10.1f} {mir_mean:>12.1f} | "
              f"{w_p:>11.4f} {w_sig:<6s} | {t_p:>11.4f} {t_sig:<6s}")

    # -- Test 3: Friedman (all 4 groups) --
    print(f"\n  {'-' * 80}")
    print(f"  FRIEDMAN TEST (CMS D1 vs CMS D2 vs Mirror D1 vs Mirror D2)")
    print(f"  {'-' * 80}")
    print(f"  {'AoI':<25} | {'Chi2':>8} {'p-value':>11} {'Bonf.':>6} | Significant post-hoc pairs")
    print(f"  {'-' * 25}-+-{'-' * 8}-{'-' * 11}-{'-' * 6}-+-{'-' * 40}")

    pair_names = list(combinations(groups, 2))  # 6 pairs
    n_pairs = len(pair_names)

    for lbl in aoi_order:
        g_vals = {}
        for g in groups:
            vals = []
            for tp in common_tps_4:
                vals.append(get_val(g, tp, lbl))
            g_vals[g] = np.array(vals)

        # Friedman
        try:
            all_same = all(np.all(g_vals[groups[0]] == g_vals[g]) for g in groups[1:])
            if all_same:
                f_stat, f_p = 0, 1.0
            else:
                f_stat, f_p = stats.friedmanchisquare(*[g_vals[g] for g in groups])
        except Exception:
            f_stat, f_p = np.nan, 1.0
        results["friedman"][lbl] = (f_stat, f_p)

        f_sig = sig_marker(f_p)

        # Post-hoc pairwise Wilcoxon (only if Friedman p < 0.05)
        results["posthoc"][lbl] = {}
        sig_pairs = []
        if f_p < 0.05:
            for g1, g2 in pair_names:
                try:
                    if np.all(g_vals[g1] == g_vals[g2]):
                        ph_stat, ph_p = 0, 1.0
                    else:
                        ph_stat, ph_p = stats.wilcoxon(g_vals[g1], g_vals[g2])
                except Exception:
                    ph_stat, ph_p = np.nan, 1.0
                results["posthoc"][lbl][(g1, g2)] = (ph_stat, ph_p)
                # Bonferroni for pairs: correct for 6 pairs × 9 AoIs
                ph_bonf = min(ph_p * n_pairs * BONFERRONI, 1.0)
                if ph_bonf < 0.05:
                    sig_pairs.append(f"{g1} vs {g2} (p={ph_p:.4f})")

        pair_str = ", ".join(sig_pairs) if sig_pairs else "-"
        print(f"  {lbl:<25} | {f_stat:>8.2f} {f_p:>11.4f} {f_sig:<6s} | {pair_str}")

    return results


# -- Run for both metrics ----------------------------------------------------
glance_stats = run_tests(glance_arrays, "Glance Count")
dwell_stats = run_tests(dwell_arrays, "Dwell Time (seconds)")


# ===========================================================================
# P-VALUE HEATMAPS
# ===========================================================================

def plot_heatmap(results, metric_name):
    """Plot heatmap of p-values (AoIs × tests)."""
    test_labels = ["Wilcoxon\n(CMS vs Mirror)", "Paired t-test\n(CMS vs Mirror)",
                   "Friedman\n(all 4 groups)"]
    test_keys = ["wilcoxon", "ttest", "friedman"]

    p_matrix = np.ones((N_AOI, 3))
    annot_matrix = [[""]*3 for _ in range(N_AOI)]

    for ai, lbl in enumerate(aoi_order):
        for ti, tkey in enumerate(test_keys):
            _, p = results[tkey].get(lbl, (np.nan, 1.0))
            p_matrix[ai, ti] = p
            p_bonf = min(p * BONFERRONI, 1.0)
            sig = sig_marker(p)
            annot_matrix[ai][ti] = f"{p:.4f}\n({p_bonf:.4f}){sig}"

    fig, ax = plt.subplots(figsize=(12, 8))

    # Custom colormap: green (significant) → yellow → red (not significant)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "sig", ["#2ecc71", "#f1c40f", "#e74c3c"], N=256
    )

    # Use log scale for better visualization
    p_display = np.clip(p_matrix, 1e-6, 1.0)

    im = ax.imshow(p_display, cmap=cmap, aspect="auto",
                   norm=mcolors.LogNorm(vmin=0.001, vmax=1.0))

    # Annotate cells
    for ai in range(N_AOI):
        for ti in range(3):
            p = p_matrix[ai, ti]
            # Use white text on dark background (small p), black on light
            text_color = "white" if p < 0.01 else "black"
            ax.text(ti, ai, annot_matrix[ai][ti],
                    ha="center", va="center", fontsize=8, color=text_color,
                    fontweight="bold" if "*" in annot_matrix[ai][ti] else "normal")

    ax.set_xticks(range(3))
    ax.set_xticklabels(test_labels, fontsize=11)
    ax.set_yticks(range(N_AOI))
    ax.set_yticklabels(aoi_order, fontsize=11)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("p-value (raw)", fontsize=11)

    # Add significance threshold lines on colorbar
    ax.set_title(f"Statistical Significance - {metric_name}\n"
                 f"Cell: raw p-value (Bonferroni-corrected p) significance\n"
                 f"* p<0.05, ** p<0.01, *** p<0.001 (after Bonferroni × {BONFERRONI})",
                 fontsize=13, fontweight="bold")

    plt.tight_layout()
    return fig


fig_gc = plot_heatmap(glance_stats, "Glance Count")
fig_dw = plot_heatmap(dwell_stats, "Dwell Time")

# ===========================================================================
# SUMMARY
# ===========================================================================

print(f"\n{'=' * 80}")
print(f"  SUMMARY - Significant results (Bonferroni-corrected p < 0.05)")
print(f"{'=' * 80}")

for metric_name, results in [("Glance Count", glance_stats), ("Dwell Time", dwell_stats)]:
    print(f"\n  {metric_name}:")
    any_sig = False
    for lbl in aoi_order:
        sigs = []
        for tname, tkey in [("Wilcoxon", "wilcoxon"), ("t-test", "ttest"), ("Friedman", "friedman")]:
            _, p = results[tkey].get(lbl, (np.nan, 1.0))
            p_bonf = min(p * BONFERRONI, 1.0)
            if p_bonf < 0.05:
                sigs.append(f"{tname} (p_bonf={p_bonf:.4f})")
        if sigs:
            print(f"    {lbl}: {', '.join(sigs)}")
            any_sig = True
    if not any_sig:
        print(f"    (none)")

plt.show()
print("\nDone!")
