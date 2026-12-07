# From Pixel-Wise Classification to Terrain-Aware Flood Mapping

Code, results and figures for the CSCI 6600 (Geospatial Data Science, Fall 2026) final report
*From Pixel-Wise Classification to Terrain-Aware Flood Mapping: A Comparative Study of Spatial
Information for SAR* by Sharmin Akter Milu.

A pixel classifier (gradient boosting or a U-Net) turns Sentinel-1 radar (VV, VH) into a water
probability for every pixel. Two clean-ups are then compared: plain neighbour smoothing (an MRF) and the
hidden Markov contour tree (HMCT), which uses Copernicus GLO-30 elevation and the rule that water above
dry ground is unlikely. Every method is tested on the 11 floods of Sen1Floods11, each flood held out in
turn, with all settings tuned without the test flood.

## Quick check (a few minutes, no data download)

```bash
pip install -r requirements.txt
python -m tests.test_spatial
python step19_report_figures.py
```

The test checks that the tree is valid and that HMCT's max-sum inference finds the same best labelling as
trying every labelling (300 random terrains). The second command rebuilds Figures 2, 4, 5 and 6 of the
report from the CSV files in `results/` into `results/figures/`; Figure 3 needs the intermediate files of
a full run and is skipped with a message. A full run of all steps is described under Reproduce.

## Where to start

| Report part | Code |
|---|---|
| Algorithm 1 (join tree, union-find) | `floodmap/spatial.py`: `_find`, `_join_tree`, `contour_tree` |
| Algorithm 2 (exact two-pass max-sum inference) | `floodmap/spatial.py`: `_max_sum`, `hmct` |
| MRF baseline (ICM) | `floodmap/spatial.py`: `mrf_icm` |
| Algorithm 3 (nested leave-one-flood-out tuning of cut-off and strength) | `step15_calibrated.py`: `score_grid`, `fold` |
| Proposition 1 (exactness) checked by brute force | `tests/test_spatial.py` |
| Classifiers | `floodmap/classify.py` (gradient boosting), `floodmap/unet.py` (U-Net) |
| Data loading, valid pixels, relief | `floodmap/data.py` |
| IoU and confusion counts | `floodmap/metrics.py` |

Every script and module starts with a short description of what it does, what it reads and what it writes.

## Report tables and figures → code and result files

| In the report | Made by | Result file |
|---|---|---|
| Figure 1 (case-study maps) | `step20_report_case_maps.py` | `results/figures/fig_cases.png` |
| Figure 2 (join-tree example) | `step19_report_figures.py` | `results/figures/fig_tree.pdf` |
| Figure 3 (water kept by HMCT) | `step19_report_figures.py` | `results/figures/fig_kept.pdf` |
| Table 2 (data and IoU per flood) | `step10_p4_report.py`, `step15_calibrated.py` | `results/p4/t1.csv`, `results/calibrated/k3_by_event.csv` |
| Table 3 (precision, recall, IoU, flood-water IoU) | `step15_calibrated.py` | `results/calibrated/k1_calibrated_methods_mean_of_11_events.csv` |
| Table 4 (paired tests) | `step15_calibrated.py` | `results/calibrated/k2_paired_comparisons.csv` |
| Figure 4 (gain per flood) | `step19_report_figures.py` | `results/figures/fig_perflood.pdf` (from `k3_by_event.csv`) |
| Figure 5 (gain by relief, bootstrap intervals) | `step15_calibrated.py`, `step19_report_figures.py` | `results/calibrated/k4_gain_by_relief.csv`, `results/figures/fig_relief.pdf` |
| Figure 6 (FABDEM, added elevation error, random surface) | `step16_calibrated_dem.py`, `step19_report_figures.py` | `results/calibrated_dem/e1_calibrated_elevation_surfaces_mean_of_11_events.csv`, `results/figures/fig_elevation.pdf` |
| Table 5 (simpler options: Otsu, HAND, elevation as input) | `step6_baselines.py`, `step9_baselines_analysis.py` | `results/baselines/a1_all_methods_mean_iou_of_11_events.csv` |
| Official train/test split | `step11_official_split.py`, `step15_calibrated.py` | `results/calibrated/k6_official_split_calibrated.csv` |
| Table 6 (run time) | `step10_p4_report.py` | `results/p4/t4.csv` |
| Tuning example (test flood USA) | `step18_tuning_example.py` | `results/calibrated/k8_tuning_example_USA.csv` |
| Chosen cut-offs and strengths | `step15_calibrated.py` | `results/calibrated/k5_chosen_settings.csv` |

Table numbers follow the order of the tables in the report (Table 1 is the related-work table).

### Method names in the code and result files

| Code name | In the report |
|---|---|
| `M1` | gradient boosting alone, cut-off 0.5 |
| `M1t` | gradient boosting alone, tuned cut-off |
| `M2t` | gradient boosting + MRF, tuned |
| `M5t` | gradient boosting + HMCT, tuned |
| `M3`, `M4` | boosting with relative elevation as a third input, alone and + MRF (Table 5) |
| `U1`, `U1t`, `U2t`, `U5t` | the same for the U-Net |
| suffix `_fabdem` | HMCT on FABDEM instead of GLO-30 |
| suffix `_broad1` … `_broad8` | HMCT on GLO-30 with 1 … 8 m of smooth added error |
| suffix `_purebroad` | HMCT on a random smooth surface (no real terrain) |
| `AW`, `FW` | IoU on all water, and on flood water only (JRC permanent water removed) |

## Layout

| Path | Contents |
|---|---|
| `get_sen1floods11.py` | Downloads S1Hand, LabelHand, JRCWaterHand for all 446 chips into `data/<Event>/` |
| `get_dem.py` | Builds `<Chip>_DEM.tif` from Copernicus GLO-30 on each chip's 10 m grid (bilinear); `get_dem.py hand` builds `<Chip>_HAND.tif` |
| `get_fabdem.py` | Builds `<Chip>_FABDEM.tif` from FABDEM V1-2 in the same way; also fetches the official split lists |
| `floodmap/` | Shared library: data, classifiers, MRF and HMCT, elevation surfaces, tuning, metrics |
| `step1_classifiers.py` … `step5_combine_seeds.py` | Classifiers, MRF, HMCT, statistics and seed combination at cut-off 0.5 |
| `step6_baselines.py`, `step9_baselines_analysis.py` | Otsu and HAND baselines (Table 5) |
| `step7_unet.py`, `step8_unet_spatial.py` | U-Net classifier, and MRF and HMCT on its output |
| `step10_p4_report.py` | Data summary and run time (Tables 2 and 6) |
| `step11_official_split.py` | The dataset's own train/test split |
| `step12_dem_experiments.py`, `step13_dem_analysis.py` | HMCT on FABDEM and on noisy elevation, cut-off 0.5 |
| `step14_controls.py` | Tuned cut-off and random-surface controls |
| `step15_calibrated.py` | **Main experiment**: cut-off and strength tuned for every method (Algorithm 3) |
| `step16_calibrated_dem.py` | The elevation experiments redone with tuned settings (Figure 6) |
| `step17_relief_gate.py` | Extra test, not in the report: HMCT on hilly chips only, MRF on flat chips |
| `step18_tuning_example.py` | Worked example of one tuning round |
| `step19_report_figures.py`, `step20_report_case_maps.py` | The report's figures → `results/figures/` |
| `tests/test_spatial.py` | Checks that the tree is valid and that max-sum equals brute force |
| `results/` | All tables (CSV) and figures; `results/RESULTS.md` is the full log of every run |

`results/RESULTS.md` records the experiments in the order they were run. Its sections 1–10 use the
fixed cut-off 0.5; sections 11–12 (tuned cut-offs) are the numbers used in the report.

Not in this repository (too large or local only): `data/` (see Data below), `work/` (intermediate
probabilities and tuning logs, about 48 GB, rebuilt by the steps), `logs/` and `.venv/`.

## Data

The per-chip inputs (1.8 GB) are attached to the release
[data-v1](https://github.com/SharminMilu/flood_project/releases/tag/data-v1). Unzip each file in this
folder; the files land in `data/<Event>/`.

| File | Contents | Size |
|---|---|---|
| `sen1floods11_chips.zip` | Sentinel-1 radar (`S1Hand`), hand labels (`LabelHand`), JRC water (`JRCWaterHand`), split lists | 699 MB |
| `dem_glo30.zip` | Copernicus GLO-30 elevation per chip (`*_DEM.tif`) | 347 MB |
| `hand.zip` | Height above nearest drainage per chip (`*_HAND.tif`) | 403 MB |
| `fabdem.zip` | FABDEM elevation per chip (`*_FABDEM.tif`) | 334 MB |

```powershell
gh release download data-v1 --repo SharminMilu/flood_project
Get-ChildItem *.zip | ForEach-Object { Expand-Archive $_ -DestinationPath . -Force }
```

Instead of the release, the same files can be rebuilt with `get_sen1floods11.py`, `get_dem.py`,
`get_dem.py hand` and `get_fabdem.py`.

Sources and licences: Sen1Floods11 (Bonafilia et al. 2020, CC BY 4.0); Copernicus DEM GLO-30
(© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the
European Union and ESA); ASF Global 30 m HAND (derived from GLO-30); FABDEM (Hawker et al. 2022,
CC BY-NC-SA 4.0, non-commercial use only).

## Reproduce

Python 3.12 with the packages in `requirements.txt` (for the U-Net steps on a GPU, install the CUDA build
of torch as noted there):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

A full run needs about 25–30 hours, an NVIDIA GPU for steps 7–8 and about 48 GB of disk for `work/`.
Then, from this folder (Windows paths shown; on macOS or Linux use `.venv/bin/python`):

```bash
.venv/Scripts/python.exe get_sen1floods11.py
.venv/Scripts/python.exe get_dem.py
.venv/Scripts/python.exe get_dem.py hand
.venv/Scripts/python.exe -m tests.test_spatial
.venv/Scripts/python.exe step1_classifiers.py 0
.venv/Scripts/python.exe step2_mrf.py 0
.venv/Scripts/python.exe step3_hmct.py 0
.venv/Scripts/python.exe step4_analysis.py 0
.venv/Scripts/python.exe step5_combine_seeds.py 0 1 2
.venv/Scripts/python.exe step6_baselines.py 0
.venv/Scripts/python.exe step7_unet.py 0
.venv/Scripts/python.exe step8_unet_spatial.py 0
.venv/Scripts/python.exe step9_baselines_analysis.py
.venv/Scripts/python.exe step10_p4_report.py
.venv/Scripts/python.exe step11_official_split.py
.venv/Scripts/python.exe get_fabdem.py download
.venv/Scripts/python.exe get_fabdem.py build
.venv/Scripts/python.exe step12_dem_experiments.py check
.venv/Scripts/python.exe step12_dem_experiments.py fabdem
.venv/Scripts/python.exe step12_dem_experiments.py noise
.venv/Scripts/python.exe step13_dem_analysis.py
.venv/Scripts/python.exe step14_controls.py
.venv/Scripts/python.exe step15_calibrated.py
.venv/Scripts/python.exe step16_calibrated_dem.py
.venv/Scripts/python.exe step17_relief_gate.py
.venv/Scripts/python.exe step18_tuning_example.py
.venv/Scripts/python.exe step19_report_figures.py
.venv/Scripts/python.exe step20_report_case_maps.py
```

Repeat steps 1–4, 6 and 7–8 for seeds 1 and 2 before step 5. On a 16-core laptop, step 1 takes about
40 minutes per seed (132 classifier fits) and steps 2–4 about 10 minutes. Step 7 trains 66 U-Nets
(11 outer, 55 for tuning) at about 5 minutes each on an 8 GB laptop GPU, so about 5.6 hours per seed;
step 8 takes about 5 minutes. Step 11 takes about 10 minutes per seed, step 12 about 2 minutes per run
(55 runs; run one job at a time), step 14 about 40 minutes, step 15 about 4 hours, and steps 19–20 under
a minute.
