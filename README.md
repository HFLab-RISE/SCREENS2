# SCREENS2

Open scripts and assets from the SCREENS2 project (Vinnova grant 2023-00755). The project studies how drivers of heavy vehicles use screens and mirrors. The scripts process eye-tracking, EEG and vehicle data from on-road and driving-simulator studies.

No participant data is included in this repository. The scripts expect you to point them at your own copy of the data.

## Contents

| Folder | Study | Language |
|---|---|---|
| [`onroad-cms-vs-mirror/imotions-pipeline`](onroad-cms-vs-mirror/imotions-pipeline) | On-road study: preparing iMotions/Smart Eye exports, and AOI, dwell, glance, fixation and saccade analyses | R, Python |
| [`onroad-cms-vs-mirror/eeg-gaze-analysis`](onroad-cms-vs-mirror/eeg-gaze-analysis) | On-road study comparing a camera-monitor system (CMS) with conventional mirrors: merging eye-tracking, EEG and GPS data, then glance, dwell, blink, pupil, workload and subjective analyses with statistics | Python |
| [`simulator-study`](simulator-study) | Truck driving-simulator study: AOI glances and dwell time by intersection phase and risk, gaze distribution, driving events, and repeated-measures ANOVA | Python |

Each folder has its own README covering its processing pipeline, expected input files and dependencies.

## Requirements

- **Python 3.10+** with `pandas`, `numpy`, `scipy`, `matplotlib`, `pingouin`, `statsmodels` and `plotly`:
  ```
  pip install -r requirements.txt
  ```
- **R** (for `imotions-pipeline` only) with `data.table`, `ggplot2`, `scales`, `patchwork`, `viridis`, `igraph`, `ggraph` and `bit64`.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 RISE Research Institutes of Sweden AB.
