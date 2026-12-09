"""
gaze_scatter_reversing.py

Gaze-position scatter plot for the REVERSING section.
One dot per glance (mean heading/pitch during the glance), sized by duration.
Layout: 2 rows (CMS / Mirror) × 2 columns (Drive 1 / Drive 2).

Data source: raw iMotions CSVs in CMS/ and Optical/ folders.
Axes: ET_GazeHeading (deg) vs ET_GazePitch (deg).

TP1_ONLY = True  →  single-participant plot saved to
    All TPs (100ms)/Reversing/TP1_gaze_scatter_reversing.png
"""

import os, sys, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.environ.get("CMS_STUDY_DIR", os.getcwd())
MERGED_DIR = os.path.join(BASE_DIR, "merged")
OUT_DIR    = os.path.join(BASE_DIR, "All TPs (100ms)", "Reversing")
os.makedirs(OUT_DIR, exist_ok=True)

SECTION        = "both"     # "reversing", "driving", or "both"
PLOT_MODE      = "glances"  # "glances" = one dot per glance  |  "raw" = every ET sample
PLOT_LEVEL     = "group"    # "tp" = per-participant  |  "group" = all TPs pooled
TP1_ONLY       = True       # only used when PLOT_LEVEL="tp"; set False for all TPs
MAX_SAMPLES    = 1000000    # max raw samples per panel (random subsample); None = no limit
UNIFORM_DOTS   = True       # True = all glance dots same size  |  False = size by duration
UNIFORM_DOT_PX = 18         # dot size in pt² when UNIFORM_DOTS = True (per-TP)
GROUP_DOT_PX   = 8          # dot size for group plot (smaller — many more dots)

# ── Parameters ────────────────────────────────────────────────────────────────
SKIPROWS     = 29          # metadata header rows in raw iMotions files
GAP_FILL_MS  = 75          # bridge short off-AOI gaps (ms)
MIN_DUR_MS   = 100         # minimum glance duration to keep (ms)
MIN_QUALITY  = 0           # ET_GazeDirectionQuality threshold (keep > this)

# ── AOI mapping (raw integer → readable label) ────────────────────────────────
AOI_MAP = {
    -1: "No AoI",
    1:  "Left cls 2",
    2:  "Left cls 4",
    3:  "Instr. cluster",
    4:  "SID",
    5:  "Buttons",
    6:  "Right cls 2",
    7:  "Right cls 4",
    8:  "Class 5",
    9:  "Class 6",
}
# Highlight mirror AOIs — in CMS condition these are the CMS screens
MIRROR_AOIS = {1, 2, 6, 7}   # Left/Right class 2 and class 4

OTHER_AOI_COLOR = "#888888"   # mid-grey for all non-mirror named AOIs

# Condition-aware mirror AOI colors
#   class 2 (AOI 1, 6) → darker shade   class 4 (AOI 2, 7) → lighter shade
MIRROR_COLORS_BY_COND = {
    "CMS":    {1: "#E91E63", 6: "#E91E63", 2: "#F48FB1", 7: "#F48FB1"},
    "Mirror": {1: "#E65100", 6: "#E65100", 2: "#FFAB40", 7: "#FFAB40"},
}

AOI_COLORS = {-1: "#cccccc"}   # kept for raw-sample renderer fallback


def get_aoi_color(aoi_id, cond=None):
    """Return fill colour for an AOI, conditional on CMS vs Mirror."""
    if aoi_id == -1:
        return "#cccccc"
    if aoi_id in MIRROR_AOIS and cond in MIRROR_COLORS_BY_COND:
        return MIRROR_COLORS_BY_COND[cond][aoi_id]
    return OTHER_AOI_COLOR

# Reverse mapping: string AOI label (in merged CSV) → integer AOI ID
AOI_STR_TO_INT = {
    "No AoI":             -1,
    "Left (class 2)":      1,
    "Left (class 4)":      2,
    "Instrument cluster":  3,
    "SID":                 4,
    "Buttons":             5,
    "Right (class 2)":     6,
    "Right (class 4)":     7,
    "Class 5":             8,
    "Class 6":             9,
}

COND_SPECS = [
    ("CMS",    "1", "CMS D1"),
    ("CMS",    "2", "CMS D2"),
    ("Mirror", "1", "Mirror D1"),
    ("Mirror", "2", "Mirror D2"),
]

TP_LABELS = [f"TP{i}" for i in range(1, 11)]


# ── File finder ───────────────────────────────────────────────────────────────
def find_merged_file(tp, cond, drv):
    """Return path to the merged CSV for this TP / condition / drive."""
    fname = f"{tp}_{cond}_drive{drv}.csv"
    path  = os.path.join(MERGED_DIR, fname)
    return path if os.path.exists(path) else None


# ── Data loader ───────────────────────────────────────────────────────────────
SECTION_MARKERS = {
    "reversing": ("START_REVERSE", "END_REVERSE"),
    "driving":   ("START_DRIVE",   "END_DRIVE"),
}


def load_section_raw(fpath, section="reversing"):
    """
    Load gaze direction columns from a merged CSV (now contains ET_GazeHeading,
    ET_GazePitch, ET_GazeDirectionQuality added by add_gaze_direction.py).
    Returns DataFrame with: Timestamp, heading_deg, pitch_deg, aoi
    clipped to the requested section. Returns None on failure.
    """
    start_mk, end_mk = SECTION_MARKERS[section]
    needed = [
        "Timestamp", "EventMarker",
        "ET_GazeHeading", "ET_GazePitch",
        "ET_GazeDirectionQuality",
        "ET_IntersectionObjectIndex",
    ]
    try:
        df = pd.read_csv(fpath, low_memory=False, usecols=needed)
    except Exception as e:
        print(f"    ERROR reading {os.path.basename(fpath)}: {e}")
        return None

    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    em = df["EventMarker"].astype(str)
    s_rows = df[em.str.contains(start_mk, na=False)]
    e_rows = df[em.str.contains(end_mk,   na=False)]

    if len(s_rows) == 0 or len(e_rows) == 0:
        print(f"    WARNING: no {section} markers in {os.path.basename(fpath)}")
        return None

    t_start = s_rows["Timestamp"].iloc[0]
    t_end   = e_rows["Timestamp"].iloc[0]

    sec = df[(df["Timestamp"] >= t_start) & (df["Timestamp"] <= t_end)].copy()
    sec["quality"] = pd.to_numeric(sec["ET_GazeDirectionQuality"], errors="coerce").fillna(0)
    sec = sec[sec["quality"] > MIN_QUALITY].reset_index(drop=True)

    sec["heading_deg"] = np.degrees(pd.to_numeric(sec["ET_GazeHeading"], errors="coerce"))
    sec["pitch_deg"]   = np.degrees(pd.to_numeric(sec["ET_GazePitch"],   errors="coerce"))
    # Map string AOI labels to integer IDs
    sec["aoi"] = sec["ET_IntersectionObjectIndex"].map(AOI_STR_TO_INT).fillna(-1).astype(int)

    return sec[["Timestamp", "heading_deg", "pitch_deg", "aoi"]].dropna(
        subset=["heading_deg", "pitch_deg"]
    )


# ── Glance detection ──────────────────────────────────────────────────────────
def detect_glances(df):
    """
    Detect glances per AOI with gap-fill and minimum duration.
    Returns list of dicts: {aoi, heading_deg, pitch_deg, duration_ms}.
    """
    if len(df) < 2:
        return []

    ts  = df["Timestamp"].values.astype(float)
    hdg = df["heading_deg"].values
    pit = df["pitch_deg"].values
    aoi = df["aoi"].values

    n = len(ts)
    glances = []

    for target_aoi in np.unique(aoi):
        in_aoi = (aoi == target_aoi)

        # Find raw runs
        raw_runs = []
        i = 0
        while i < n:
            if in_aoi[i]:
                j = i + 1
                while j < n and in_aoi[j]:
                    j += 1
                raw_runs.append([i, j - 1])
                i = j
            else:
                i += 1

        if not raw_runs:
            continue

        # Merge runs separated by short gaps
        merged = [raw_runs[0]]
        for s, e in raw_runs[1:]:
            gap = ts[s] - ts[merged[-1][1]]
            if gap <= GAP_FILL_MS:
                merged[-1][1] = e
            else:
                merged.append([s, e])

        for s, e in merged:
            dur = ts[e] - ts[s]
            if dur < MIN_DUR_MS:
                continue
            submask = in_aoi[s:e + 1]
            glances.append({
                "aoi":         int(target_aoi),
                "heading_deg": float(np.mean(hdg[s:e + 1][submask])),
                "pitch_deg":   float(np.mean(pit[s:e + 1][submask])),
                "duration_ms": float(dur),
            })

    return glances


# ── Raw-sample panel renderer ─────────────────────────────────────────────────
def render_panel_raw(ax, df_sec, title, show_xlabel=False, show_ylabel=False,
                     cond=None):
    """Draw one scatter panel using raw ET samples (one dot per frame)."""
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, alpha=0.35, color="white", linewidth=0.8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)

    if df_sec is None or len(df_sec) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#999999")
        return 0

    df = df_sec.copy()

    # Optional subsample to avoid overplotting
    if MAX_SAMPLES is not None and len(df) > MAX_SAMPLES:
        df = df.sample(n=MAX_SAMPLES, random_state=42).sort_index()

    # Draw No AoI first (behind), then named AOIs
    priority = {-1: 0, 3: 1, 4: 1, 5: 1, 8: 1, 9: 1, 2: 2, 7: 2, 1: 3, 6: 3}
    for aoi_id in sorted(df["aoi"].unique(), key=lambda a: priority.get(a, 1)):
        mask  = df["aoi"] == aoi_id
        xs    = df.loc[mask, "heading_deg"].values
        ys    = df.loc[mask, "pitch_deg"].values
        col   = get_aoi_color(aoi_id, cond)
        alpha = 0.18 if aoi_id == -1 else 0.45
        size  = 3    if aoi_id == -1 else 5
        zord  = 2    if aoi_id == -1 else 3 + priority.get(aoi_id, 1)
        ax.scatter(xs, ys, c=col, s=size, alpha=alpha,
                   edgecolors="none", linewidths=0, zorder=zord)

    n_total  = len(df_sec)
    n_mirror = int((df_sec["aoi"].isin(MIRROR_AOIS)).sum())
    n_shown  = len(df)
    note = f"{n_total} samples\n{n_mirror} mirror"
    if n_shown < n_total:
        note += f"\n(showing {n_shown})"
    ax.text(0.02, 0.98, note,
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))

    if show_xlabel:
        ax.set_xlabel("Gaze heading (deg)  <- left  |  right ->", fontsize=8)
    if show_ylabel:
        ax.set_ylabel("Gaze pitch (deg)  down  |  up", fontsize=8)

    return n_total


# ── Glance-based panel renderer ───────────────────────────────────────────────
def render_panel(ax, glances, title, show_xlabel=False, show_ylabel=False,
                 dot_size=None, dot_alpha_named=0.75, use_duration_size=False,
                 cond=None):
    """Draw one scatter panel. Returns total glance count."""
    ax.set_facecolor("#f5f5f5")
    ax.grid(True, alpha=0.35, color="white", linewidth=0.8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)

    if not glances:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="#999999")
        return 0

    # Sort: No AoI behind, mirror AOIs on top
    priority = {-1: 0, 3: 1, 4: 1, 5: 1, 8: 1, 9: 1, 2: 2, 7: 2, 1: 3, 6: 3}
    glances_sorted = sorted(glances, key=lambda g: priority.get(g["aoi"], 1))

    by_aoi = {}
    for g in glances_sorted:
        by_aoi.setdefault(g["aoi"], []).append(g)

    for aoi_id, gl in by_aoi.items():
        xs   = np.array([g["heading_deg"] for g in gl])
        ys   = np.array([g["pitch_deg"]   for g in gl])
        durs = np.array([g["duration_ms"] for g in gl])
        if use_duration_size:
            sz = np.clip(durs * 0.05, 6, 80)
        elif dot_size is not None:
            sz = dot_size
        elif UNIFORM_DOTS:
            sz = UNIFORM_DOT_PX
        else:
            sz = np.clip(durs * 0.05, 6, 80)
        col   = get_aoi_color(aoi_id, cond)
        alpha = 0.25 if aoi_id == -1 else dot_alpha_named
        zord  = 2     if aoi_id == -1 else 3 + priority.get(aoi_id, 1)
        ax.scatter(xs, ys, c=col, s=sz, alpha=alpha,
                   edgecolors="none", linewidths=0, zorder=zord)

    n_total  = len(glances)
    n_mirror = sum(1 for g in glances if g["aoi"] in MIRROR_AOIS)
    ax.text(0.02, 0.98,
            f"{n_total} glances\n{n_mirror} mirror",
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85))

    if show_xlabel:
        ax.set_xlabel("Gaze heading (deg)  <- left  |  right ->", fontsize=8)
    if show_ylabel:
        ax.set_ylabel("Gaze pitch (deg)  down  |  up", fontsize=8)

    return n_total


# ── Legend ────────────────────────────────────────────────────────────────────
def add_legend(fig, raw_mode=False, force_size_legend=False):
    patches = [
        mpatches.Patch(color="#cccccc",        label="No AoI"),
        mpatches.Patch(color="#E91E63",        label="CMS cls 2"),
        mpatches.Patch(color="#F48FB1",        label="CMS cls 4"),
        mpatches.Patch(color="#E65100",        label="Mirror cls 2"),
        mpatches.Patch(color="#FFAB40",        label="Mirror cls 4"),
        mpatches.Patch(color=OTHER_AOI_COLOR,  label="Other AOI"),
    ]
    show_sizes = force_size_legend or (not raw_mode and not UNIFORM_DOTS)
    if raw_mode:
        handles = patches
        title   = "AOI colour  (raw ET samples)"
    elif show_sizes:
        size_hdl = [
            plt.scatter([], [], s=np.clip(d * 0.05, 6, 80), c="grey",
                        alpha=0.6, label=f"{d} ms")
            for d in [100, 300, 600, 1200]
        ]
        handles = patches + size_hdl
        title   = "AOI colour  |  dot size = glance duration"
    else:
        handles = patches
        title   = "AOI colour  (uniform dot size)"
    fig.legend(
        handles=handles,
        loc="lower center", ncol=len(handles),
        fontsize=7.5, framealpha=0.9,
        bbox_to_anchor=(0.5, -0.04),
        title=title,
        title_fontsize=8,
    )


# ── Main plot function ────────────────────────────────────────────────────────
def plot_section_scatter(tp, section="reversing"):
    sec_label = section.capitalize()
    print(f"\n=== {tp} — {sec_label} ===")

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.30, "wspace": 0.08},
    )
    if PLOT_MODE == "raw":
        sub = (f"raw ET samples  |  quality > {MIN_QUALITY}"
               + (f"  |  max {MAX_SAMPLES}/panel shown" if MAX_SAMPLES else ""))
    elif UNIFORM_DOTS:
        sub = (f"gap-fill {GAP_FILL_MS} ms  |  min glance {MIN_DUR_MS} ms  |  "
               f"uniform dot size")
    else:
        sub = (f"gap-fill {GAP_FILL_MS} ms  |  min glance {MIN_DUR_MS} ms  |  "
               f"dot size = glance duration")
    fig.suptitle(
        f"{tp}  —  Gaze scatter during {section} section\n({sub})",
        fontsize=12, y=1.01,
    )

    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for idx, (cond, drv, label) in enumerate(COND_SPECS):
        row, col = positions[idx]
        ax = axes[row][col]

        fpath = find_merged_file(tp, cond, drv)
        if fpath is None:
            print(f"  {label}: file not found")
            ax.set_title(label, fontsize=10, fontweight="bold")
            ax.text(0.5, 0.5, "File not found", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color="#cc4444")
            continue

        print(f"  {label}: {os.path.basename(fpath)}")
        df_sec = load_section_raw(fpath, section)
        if df_sec is None or len(df_sec) == 0:
            render_panel(ax, [], label)
            continue

        if PLOT_MODE == "raw":
            print(f"    -> {len(df_sec)} raw samples")
            render_panel_raw(
                ax, df_sec, label,
                show_xlabel=(row == 1),
                show_ylabel=(col == 0),
            )
        else:
            glances = detect_glances(df_sec)
            print(f"    -> {len(glances)} glances detected")
            render_panel(
                ax, glances, label,
                show_xlabel=(row == 1),
                show_ylabel=(col == 0),
                cond=cond,
            )

    add_legend(fig, raw_mode=(PLOT_MODE == "raw"))

    if PLOT_MODE == "raw":
        mode_tag = "raw"
    elif UNIFORM_DOTS:
        mode_tag = "glances_flat"
    else:
        mode_tag = "glances"
    out_path = os.path.join(OUT_DIR, f"{tp}_gaze_scatter_{section}_{mode_tag}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Group data collection ─────────────────────────────────────────────────────
def collect_group_raw(section):
    """Pool raw ET sample DataFrames from all TPs for each condition."""
    pooled = {(c, d): [] for c, d, _ in COND_SPECS}
    n_tps  = 0
    for tp in TP_LABELS:
        tp_ok = False
        for cond, drv, _ in COND_SPECS:
            fpath = find_merged_file(tp, cond, drv)
            if fpath is None:
                continue
            df_sec = load_section_raw(fpath, section)
            if df_sec is None or len(df_sec) == 0:
                continue
            pooled[(cond, drv)].append(df_sec)
            tp_ok = True
        if tp_ok:
            n_tps += 1
            print(f"  {tp}: added")
    pooled_cat = {
        k: pd.concat(v, ignore_index=True) if v else None
        for k, v in pooled.items()
    }
    return pooled_cat, n_tps


def collect_group_glances(section):
    """
    Loop all TPs, detect glances for every condition, pool them.
    Returns: {(cond, drv): [glances_from_all_tps]}, n_tps_included
    """
    pooled   = {(c, d): [] for c, d, _ in COND_SPECS}
    n_per_tp = {(c, d): 0  for c, d, _ in COND_SPECS}
    n_tps    = 0

    for tp in TP_LABELS:
        tp_ok = False
        for cond, drv, label in COND_SPECS:
            fpath = find_merged_file(tp, cond, drv)
            if fpath is None:
                continue
            df_sec = load_section_raw(fpath, section)
            if df_sec is None or len(df_sec) == 0:
                continue
            glances = detect_glances(df_sec)
            pooled[(cond, drv)].extend(glances)
            n_per_tp[(cond, drv)] += 1
            tp_ok = True
        if tp_ok:
            n_tps += 1
            print(f"  {tp}: added")

    return pooled, n_tps, n_per_tp


# ── Group plot ────────────────────────────────────────────────────────────────
def plot_group_scatter(section, mode="glances"):
    """
    mode: "glances" = one dot per detected glance (flat or duration-sized)
          "raw"     = every ET sample (subsampled via MAX_SAMPLES)
    """
    is_raw    = (mode == "raw")
    dur_dots  = (not is_raw) and (section == "reversing")
    sec_label = section.capitalize()
    print(f"\n=== GROUP — {sec_label} ({mode}) ===")

    if is_raw:
        pooled, n_tps = collect_group_raw(section)
    else:
        pooled, n_tps, n_per_tp = collect_group_glances(section)

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10),
        sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.30, "wspace": 0.08},
    )

    if is_raw:
        sub = (f"raw ET samples  |  quality > {MIN_QUALITY}  |  "
               f"max {MAX_SAMPLES}/panel  |  all TPs pooled")
    elif dur_dots:
        sub = (f"gap-fill {GAP_FILL_MS} ms  |  min glance {MIN_DUR_MS} ms  |  "
               f"dot size = glance duration  |  all TPs pooled")
    else:
        sub = (f"gap-fill {GAP_FILL_MS} ms  |  min glance {MIN_DUR_MS} ms  |  "
               f"uniform dot size  |  all TPs pooled")

    fig.suptitle(
        f"GROUP (N={n_tps})  —  Gaze scatter during {section} section\n({sub})",
        fontsize=12, y=1.01,
    )

    # ── Compute axis limits from mirror AOI data (all conditions pooled) ──────
    MARGIN_X, MARGIN_Y = 10, 5
    if is_raw:
        all_mirror_x, all_mirror_y = [], []
        for (c, d), df in pooled.items():
            if df is not None:
                m = df["aoi"].isin(MIRROR_AOIS)
                all_mirror_x.extend(df.loc[m, "heading_deg"].tolist())
                all_mirror_y.extend(df.loc[m, "pitch_deg"].tolist())
    else:
        all_mirror_x = [g["heading_deg"] for gl in pooled.values()
                        for g in gl if g["aoi"] in MIRROR_AOIS]
        all_mirror_y = [g["pitch_deg"]   for gl in pooled.values()
                        for g in gl if g["aoi"] in MIRROR_AOIS]

    if all_mirror_x:
        xlim = (np.min(all_mirror_x) - MARGIN_X, np.max(all_mirror_x) + MARGIN_X)
        ylim = (np.min(all_mirror_y) - MARGIN_Y, np.max(all_mirror_y) + MARGIN_Y)
    else:
        xlim = ylim = None

    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for idx, (cond, drv, label) in enumerate(COND_SPECS):
        row, col = positions[idx]
        ax = axes[row][col]
        data = pooled[(cond, drv)]

        if is_raw:
            n_total = len(data) if data is not None else 0
            print(f"  {label}: {n_total} raw samples")
            render_panel_raw(
                ax, data, label,
                show_xlabel=(row == 1),
                show_ylabel=(col == 0),
                cond=cond,
            )
        else:
            print(f"  {label}: {len(data)} glances from {n_per_tp[(cond, drv)]} TPs")
            render_panel(
                ax, data, label,
                show_xlabel=(row == 1),
                show_ylabel=(col == 0),
                dot_size=None if dur_dots else GROUP_DOT_PX,
                dot_alpha_named=0.55 if dur_dots else 0.45,
                use_duration_size=dur_dots,
                cond=cond,
            )

    if xlim:
        axes[0][0].set_xlim(xlim)
        axes[0][0].set_ylim(ylim)

    add_legend(fig, raw_mode=is_raw, force_size_legend=dur_dots)

    tag      = "raw" if is_raw else ("glances_dur" if dur_dots else "glances_flat")
    out_path = os.path.join(OUT_DIR, f"GROUP_gaze_scatter_{section}_{tag}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sections = (["reversing", "driving"] if SECTION == "both" else [SECTION])

    if PLOT_LEVEL == "group":
        for sec in sections:
            for mode in ["glances", "raw"]:
                plot_group_scatter(sec, mode=mode)
    else:
        tps = ["TP1"] if TP1_ONLY else TP_LABELS
        for tp in tps:
            for sec in sections:
                plot_section_scatter(tp, sec)

    print("\nDone.")
