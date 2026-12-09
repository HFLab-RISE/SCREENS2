# On-road study: CMS vs mirrors, eye tracking and EEG

Python scripts for an on-road truck study that compared a camera-monitor system (CMS) with conventional optical mirrors. Each participant (TP1–TP10) drove two sessions (Drive 1 and Drive 2) per condition. Each session had a driving section and a reversing section.

The data sources are:
- eye tracking from Smart Eye, exported through iMotions
- EEG-based mental workload and other metrics, with GPS
- subjective ratings: KSS, VFS and NASA-TLX mental demand

## Data location

The scripts read from and write to a single study folder. Set it with the `CMS_STUDY_DIR` environment variable, or run the scripts from inside that folder:

```powershell
$env:CMS_STUDY_DIR = "D:\path\to\cms-study-data"
python preprocessing\merge_csv.py
```

Expected layout of the study folder:

```
CMS/                                    iMotions exports and EEG files, CMS condition
  CMS Mirror (1st 2hr).csv              EEG metrics, Drive 1
  CMS Mirror (2nd 2hr).csv              EEG metrics, Drive 2
  <TP>_eeg_tracking-report_CMS.xlsx     EEG tracking report with GPS
Optical/                                same, mirror condition
  Optical Mirror (1st 2hr).csv
  Optical Mirror (2nd 2hr).csv
  <TP>_eeg_tracking-report_mirrors.xlsx
merged/                                 created by preprocessing
All TPs/, All TPs (100ms)/              figure and table outputs
```

## Pipeline

### 1. Preprocessing (`preprocessing/`)

| Script | Purpose |
|---|---|
| `extract_reverse_section.py`, `extract_reverse_drive2.py`, `extract_reverse_optical.py` | Find the reversing section in each recording from its start time and event markers |
| `merge_csv.py` | Merges eye-tracking, EEG and GPS data into one condensed CSV per drive. EEG is forward-filled from 10 s windows to 60 Hz eye-tracking rows |
| `update_merged_all.py` | Adds AOI names and subjective scores to the merged CSVs |
| `add_raw_aoi.py` | Adds the raw (non-estimated) AOI intersection column |
| `add_gaze_direction.py` | Adds gaze direction columns from the raw iMotions exports |

### 2. Analysis (`analysis/`)

All analysis scripts read `merged/`.

| Group | Scripts |
|---|---|
| Data quality and thresholds | `data_quality_report.py`, `threshold_sensitivity.py`, `threshold_sensitivity_reversing.py` |
| Glance rate | `glance_rate_boxplots.py`, `glance_rate_scatter_grid.py`, `gaze_glance_rate_stacked*.py`, `gaze_mirror_rate_paired.py`, `reversing_glance_rate.py` |
| Glance duration | `glance_duration_*.py`, `gaze_glance_duration_bars.py`, `reversing_glance_duration*.py`, `plot_glance_duration*.py` |
| Glance count and dwell time | `plot_glance_count*.py`, `plot_glance_mirrors_*.py`, `plot_glance_stats.py`, `gaze_glance_count_stacked.py`, `gaze_glance_proportion_stacked.py`, `scatter_GC_GD_DT_merged*.py`, `scatter_glance_reverse.py` |
| Dwell time % with statistics | `dwell_pct_anova.py`, `dwell_pct_anova_rev.py` (repeated-measures ANOVA), `dwell_pct_art_rev.py` (aligned rank transform), `dwell_pct_nonparam_rev.py`, `dwell_pct_qqplots_*.py`, `dwell_pct_distribution*.py`, `dwell_pct_barchart*.py`, `barchart_dwell_drv.py` |
| Gaze distribution and transitions | `gaze_distribution_stacked.py`, `gaze_scatter_reversing.py`, `glance_transition_network.py`, `glance_distribution_merged.py` |
| Blinks, PERCLOS and pupil | `scatter_blink_*.py`, `blink_over_route.py`, `perclos_over_route.py`, `scatter_pupil_*.py`, `plot_pupil_boxplot.py` |
| EEG workload | `plot_mental_workload*.py`, `plot_full_timeseries*.py`, `plot_cms_vs_distance.py`, `plot_mirror_vs_distance.py`, `plot_drive2_cms_mirror_distance.py`, `scatter_eeg_reverse.py` |
| GPS route maps | `plot_gps_route_eeg.py`, `plot_gps_route_various.py`, `plot_gps_route_various_reverse.py` (interactive HTML maps) |
| Traffic and task duration | `scatter_traffic_merged*.py`, `task_duration_plot*.py`, `task_duration_reversing_only.py` |
| Subjective ratings | `barchart_subjective.py`, `linegraph_subjective.py`, `linegraph_subjective_stacked.py` |

Each script starts with a docstring describing what it does.

## Requirements

Python 3.10+ with `pandas`, `numpy`, `scipy`, `matplotlib`, `pingouin`, `statsmodels`, `plotly` and `openpyxl`. See `requirements.txt` in the repository root.
