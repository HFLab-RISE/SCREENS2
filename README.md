# SCREENS2

Shared scripts and assets from the SCREENS2 project (Vinnova grant 2023-00755).

The scripts process and analyse eye-tracking data recorded with Smart Eye and exported from iMotions during driving studies. They cover areas of interest (AOI), fixations, saccades, dwells, glances and gaze transitions.

No participant data is included in this repository.

## Repository layout

```
scripts/
  data-prep/   Preparing raw iMotions exports for analysis
  plots/       Analysis and figure scripts that run on the prepared files
```

## Processing pipeline

1. **Column extraction**: `column_extract_batch.R` (or `column_extract.R` for a single file) keeps the columns needed for analysis and writes `*_CX.csv`.
2. **Standstill filtering**: `filter_standstill_batch.R` (or `filter_standstill.R`) removes samples recorded while the vehicle was stationary and writes `*_CX_filtered.csv`.
3. **Saccade/fixation merge**: `saccade_fixations_SEscript_v2.py` (Python) or `saccade_fixation_merge.R` with `paths_saccade_fixation_merge.R` (R) merges Smart Eye event data (`data-eme-imotions.csv`) with the AOI data and writes `*_CX_filtered_SaFi.csv`.
4. **Analysis and plots**: the scripts in `scripts/plots/` read the `*_SaFi.csv` files, or the raw exports for the data-quality scripts.

Each script begins with a header that describes its purpose, input and output.

### data-prep

| Script | Purpose |
|---|---|
| `column_extract.R` / `column_extract_batch.R` | Column extraction for one file or a whole folder |
| `filter_standstill.R` / `filter_standstill_batch.R` | Removes standstill periods |
| `saccade_fixations_SEscript.py` | Tags saccade and fixation events onto the raw AOI data (version 1) |
| `saccade_fixations_SEscript_v2.py` | Same as above, run on the filtered `_CX_filtered.csv` files |
| `saccade_fixation_merge.R` | R function that merges events with AOI data |
| `paths_saccade_fixation_merge.R` | Path configuration and batch runner for `saccade_fixation_merge.R` |
| `count_AoI_rows+plot.R` | AOI validation and plot for a single participant |
| `datareduction_filterstandstill_legacy.R` | Earlier combined column extraction and filtering script, kept for reference |

### plots

| Script | Purpose |
|---|---|
| `count_AoI_rows+plot.R` / `_batch.R` | AOI time distribution for one or all participants |
| `row_counts_AoI.R` | AOI data quality and coverage |
| `gaze_quality_5min_bins.R` / `_noStandStill.R` | Gaze quality over time in 5-minute bins |
| `dwell_times.R` | Dwell duration analysis (produces `all_dwells.csv`) |
| `dwell_count_AoI.R` | Dwell counts per AOI |
| `dwell_distribution_by_participant.R` | Dwell distribution per participant and AOI (needs `all_dwells.csv`) |
| `total_dwell_time_AoI.R` | Total dwell time per AOI |
| `fix_duration+fix_count.R` / `_zoomed.R` | Fixation duration and count, for all AOIs or a selected set |
| `fixation_duration_v2.R` | Fixation analysis with more robust error handling |
| `fixation_transitions.R` | Fixation-based AOI transitions |
| `glance_rate.R`, `mean_glance_duration.R`, `total_glance_time.R` | Glance metrics per AOI |
| `total_time_AoI.R` | Percentage of time per AOI |
| `transitions_v2.R` | AOI glance time and attention allocation |
| `total_transition_time_and_percent_of_total_driving_time.R` | Transition time as a share of driving time |
| `saccade_ampl_AoI.R`, `saccades_over_time.R` | Saccade amplitude per AOI and over time |
| `extract_samples.R` | Writes a small sample file from a large export for testing |

## Requirements

- **R** with `data.table`, `ggplot2`, `tools`, `scales`, `patchwork`, `viridis`, `igraph`, `ggraph` and `bit64`:
  ```r
  install.packages(c("data.table", "ggplot2", "scales", "patchwork", "viridis", "igraph", "ggraph", "bit64"))
  ```
- **Python 3** with `pandas` and `numpy`.

## Usage

Input and output paths are set at the top of each script (`input_file`, `input_dir`, `log_dir`, `output_dir` and so on). Change them to point at your local data before running. Some scripts write their outputs to the current working directory.

## Contributing

Add new scripts under `scripts/`, or add assets under `assets/`, with a short header comment describing purpose, input and output. Never commit participant data. `.gitignore` excludes `*.csv`, `*.xlsx` and `*.png` by default.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 RISE Research Institutes of Sweden AB.
