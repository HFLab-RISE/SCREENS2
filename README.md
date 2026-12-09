# SCREENS2

Open scripts and assets from the SCREENS2 project (Vinnova grant 2023-00755). The project studies how drivers of heavy vehicles use screens and mirrors. The scripts process eye-tracking, EEG and vehicle data from on-road and driving-simulator studies.

No participant data is included in this repository. The scripts expect you to point them at your own copy of the data.

## Contents

| Folder | Study | Language |
|---|---|---|
| [`existing-system-study`](existing-system-study) | Existing system study: preparing iMotions/Smart Eye exports, and AOI, dwell, glance, fixation and saccade analyses | R, Python |
| [`onroad-cms-vs-mirror`](onroad-cms-vs-mirror) | On-road study comparing a camera-monitor system (CMS) with conventional mirrors: merging eye-tracking, EEG and GPS data, then glance, dwell, blink, pupil, workload and subjective analyses with statistics | Python |
| [`simulator-study`](simulator-study) | Truck driving-simulator study: AOI glances and dwell time by intersection phase and risk, gaze distribution, driving events, and repeated-measures ANOVA | Python |

Each folder has its own README covering its processing pipeline, expected input files and dependencies.

## Requirements

- **Python 3.10+** with `pandas`, `numpy`, `scipy`, `matplotlib`, `pingouin`, `statsmodels` and `plotly`:
  ```
  pip install -r requirements.txt
  ```
- **R** (for `existing-system-study` only) with `data.table`, `ggplot2`, `scales`, `patchwork`, `viridis`, `igraph`, `ggraph` and `bit64`.

## Citation

If you use these scripts in your work, please cite the repository:

> RISE Research Institutes of Sweden (2026). *SCREENS2: Eye-tracking, EEG and driving-data analysis scripts* [Computer software]. https://github.com/HFLab-RISE/SCREENS2

```bibtex
@software{screens2_scripts_2026,
  author    = {{RISE Research Institutes of Sweden}},
  title     = {{SCREENS2}: Eye-tracking, {EEG} and driving-data analysis scripts},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/HFLab-RISE/SCREENS2},
  note      = {SCREENS2 project, Vinnova grant 2023-00755}
}
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 RISE Research Institutes of Sweden AB.
