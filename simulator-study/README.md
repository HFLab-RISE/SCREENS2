# Driving-simulator study

Python scripts for a truck driving-simulator study that examined where drivers look when approaching intersections under different conditions. Intersections were either risky or non-risky by design. Each approach is split into phases: pre-planning, planning, and the intersection itself.

Eye tracking was recorded with Smart Eye and exported through iMotions. Simulator vehicle data and risk events were streamed through LSL.

## Data location

The scripts read from and write to a single study folder. Set it with the `SIM_STUDY_DIR` environment variable, or run the scripts from inside that folder:

```powershell
$env:SIM_STUDY_DIR = "D:\path\to\simulator-study-data"
python preprocessing\simplify_imotions.py
```

Expected layout of the study folder:

```
TP data/
  <TP>/                              raw iMotions CSV exports per participant
  Simplified/                        created by simplify_imotions.py, read by all analysis scripts
DistractionTaskTimestamps/           <TP>_distraction_tasks.txt per participant
designed_risky_intersections.csv     one row per intersection pass
AOI descriptions.txt                 AOI index-to-name mapping (a copy is in this folder)
```

`designed_risky_intersections.csv` is semicolon-separated, with these columns:

```
tp;designed_risk;preplanning_entry_ts;planning_entry_ts;intersection_entry_ts
```

- `designed_risk` is 1 for a risky intersection and 0 for a non-risky one.
- The `*_ts` columns are timestamps marking entry to each phase.

## Pipeline

### 1. Preprocessing (`preprocessing/`)

| Script | Purpose |
|---|---|
| `simplify_imotions.py` | Reduces each iMotions export to eye-tracking rows (60 Hz) and selected columns. It matches simulator (LSL) data and distraction-task events to the nearest eye-tracking sample |
| `detect_aoi_glances.py` | Detects glances to each AOI from the simplified data |
| `count_event_markers.py` | Counts hard-brake, hard-deceleration and evasive-steering events per condition |

### 2. Analysis (`analysis/`)

| Group | Scripts |
|---|---|
| AOI dwell time | `plot_aoi_dwell_group*.py`, `plot_aoi_dwell_per_condition*.py`, `plot_aoi_dwell_by_phase_risky_rawsamples.py`, `plot_aoi_time_all_tp.py`, `plot_aoi_stacked_bars.py` |
| Risky intersections by phase | `plot_aoi_glance_metrics_by_phase_risky.py`, `plot_aoi_phase_condition_combined_risky.py`, `plot_aoi_phase_contrasts_risky.py`, `plot_sigma_h_by_phase_risky.py` |
| Gaze position and transitions | `plot_gaze_distribution.py`, `plot_gaze_raw_risky.py`, `plot_glance_scatter_risky.py`, `plot_glance_scatter_3d.py`, `plot_glance_scatter_3d_interactive.py`, `plot_glance_transition_risky.py` |
| Statistics | `stats_rmanova_risky_aoi.py` (repeated-measures ANOVA), `plot_normality.py` |
| Data quality | `plot_quality_metrics.py`, `plot_quality_boxplot.py` |
| Driving behaviour and route | `plot_speed_brake_allTP.py`, `plot_event_counts_barchart.py`, `plot_event_counts_boxplot.py`, `plot_route_all_tp.py`, `plot_route_phases.py`, `animate_route.py` |

Each script starts with a docstring describing what it does.

## Requirements

Python 3.10+ with `pandas`, `numpy`, `scipy`, `matplotlib`, `pingouin` and `plotly`. See `requirements.txt` in the repository root.
