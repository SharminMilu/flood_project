# How much does spatial information help SAR flood mapping?

A controlled comparison on Sen1Floods11: five methods that share one classifier,
one feature pipeline and one evaluation, each differing from its comparison
method in exactly one component. Results: [results/RESULTS.md](results/RESULTS.md).

## Layout

| Path | Contents |
|---|---|
| `get_sen1floods11.py` | Downloads S1Hand, LabelHand, JRCWaterHand for all 446 chips into `data/<Event>/` |
| `get_dem.py` | Builds `<Chip>_DEM.tif` from Copernicus GLO-30 on each chip's grid; `get_dem.py hand` builds `<Chip>_HAND.tif` from ASF Global 30 m HAND |
| `floodmap/data.py` | Loading, valid mask, relative elevation, relief; cache in `work/cache/` |
| `floodmap/classify.py` | Gradient-boosting pixel classifier |
| `floodmap/spatial.py` | MRF/ICM and the hidden Markov contour tree (numba) |
| `floodmap/tuning.py` | Inner leave-one-event-out tuning of each spatial model |
| `floodmap/metrics.py` | Confusion counts and IoU summaries |
| `floodmap/unet.py` | U-Net pixel classifier (PyTorch, GPU) |
| `step1_classifiers.py` … `step5_combine_seeds.py` | Main pipeline: M1–M5, analysis, seed combination |
| `step6_baselines.py` | Otsu and HAND baselines |
| `step7_unet.py`, `step8_unet_spatial.py` | U-Net (U1), and MRF (U2) and contour tree (U5) on its output |
| `step9_baselines_analysis.py` | Baseline comparisons and the relief analysis on U-Net output → `results/baselines/` |
| `step10_p4_report.py` | Data summary, precision/recall/F1, run time and case-study maps for the P4 report → `results/p4/` |
| `get_fabdem.py` | Fetches only the needed FABDEM V1-2 tiles (1 GB) and builds `<Chip>_FABDEM.tif`; also fetch the split lists into `data/splits/` from `v1.1/splits/flood_handlabeled/` in the Sen1Floods11 bucket |
| `floodmap/terrain.py` | Elevation surfaces for the contour tree: GLO-30, FABDEM, added noise, pure random |
| `step11_official_split.py` | The dataset's train/valid/test/Bolivia split → `results/official/` |
| `step12_dem_experiments.py`, `step13_dem_analysis.py` | Contour tree on FABDEM and noisy elevation → `results/dem/` |
| `step14_controls.py` | No-terrain controls: tuned threshold, random surface → `results/controls/` |
| `step15_calibrated.py` | Threshold tuned for every method: the fair comparison → `results/calibrated/` |
| `step16_calibrated_dem.py` | The elevation experiments of steps 12–13 redone with tuned threshold and strength → `results/calibrated_dem/` |
| `step17_relief_gate.py` | Relief-gated contour tree: HMCT on hilly chips, MRF on flat chips → `results/calibrated/` |
| `step18_tuning_example.py` | Worked example of the inner tuning for one round (test flood USA) → `results/calibrated/` |
| `tests/test_spatial.py` | Exactness checks for the spatial models |
| `results/` | Tables and figures (per seed and combined) |
| `work/` | Intermediate probabilities, counts and tuning logs (`work/tuning/seed<s>_<model>_<methods>.csv`, one per tuning run; ~48 GB, regenerable) |
| `logs/` | Console output of every run |
| `original/` | The earlier project's code, handover and tables, kept for reference only |

Not in this repository (too large or local only): `data/` (see Data below), `work/`, `logs/`,
`original/` and `.venv/`.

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

Python 3.12 environment (created with uv):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv numpy scikit-learn scipy rasterio pandas matplotlib numba statsmodels
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128
```

Then, from this folder (Windows paths shown):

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
```

Repeat steps 1–4 and 6 for seeds 1 and 2 before step 5 (steps 7–8 optionally). On a 16-core laptop, step 1
takes about 40 minutes per seed (132 classifier fits), steps 2–4 about 10 minutes.
Step 7 trains 66 U-Nets (11 outer, 55 for tuning) at about 5 minutes each on an
8 GB laptop GPU, so about 5.6 hours per seed; step 8 takes about 5 minutes.
Step 11 takes about 10 minutes per seed, step 12 about 2 minutes per run (55 runs;
run one job at a time: a worker pool crashed once with several running), step 14 about 40 minutes
and step 15 about 4 hours.
