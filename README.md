# PLATO

Code for the paper *Freezing Soil and Saturated Air as Natural References Against Shared Drift in Sensor Networks* by Minhyeok Lee.

PLATO corrects the drift of soil thermometers and humidity sensors with two natural states of known value. Freezing soil stays near 0 °C, and air saturates at 100 % relative humidity. The method finds these states in the readings after the sensors have drifted, separates the drift that all sensors share from the drift of each sensor, and also corrects sensors that never reach such a state.

This repository contains the method, the comparison methods and all experiments of the paper and of its supplementary material. Data, results and trained networks are not included. The code creates the results from the public records listed below. Section, table and figure numbers refer to the paper, and numbers with the prefix S to its supplementary material.

## Contents

```
README.md
requirements.txt     package versions
run_all.sh           all steps in order
code/
  plato.py           the method
  baselines.py       ten blind methods and three rules used for comparison
  networks.py        field networks, settings for soil and air, added drift
  common.py          evaluation shared by all experiments
  prepare_data.py    downloaded files -> hourly tables
  run_*.py           experiments
  make_figure_data.py, make_tables.py, fig_*.py, figdata.py, figstyle.py
  fonts/             Inter typeface for the figures, with its license
data/                downloaded data (created by you)
cache/               hourly tables and trained neural networks (created by the code)
results/             numerical results, one JSON or NPZ file per experiment (created by the code)
tables/  figures/    LaTeX rows and PDF figures of the paper (created by the code)
```

All paths are relative to the repository. The environment variables `PLATO_DATA`, `PLATO_CACHE`, `PLATO_RESULTS`, `PLATO_TABLES` and `PLATO_FIGURES` select other folders. The hourly tables in `cache/` need about 1.1 GB.

## Environment

Python 3.13 with the packages of `requirements.txt`, which are the versions used for the paper. A GPU is not needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Input data

All records are public. Download the files below and place them as shown.

| Record | Source | License | File | Place |
|---|---|---|---|---|
| Samoylov | [10.1594/PANGAEA.905236](https://doi.org/10.1594/PANGAEA.905236), files also at [Zenodo record 3414193](https://zenodo.org/records/3414193) | CC BY 4.0 | `soil_lv1.zip` | unpack to `data/samoylov/soil_lv1/*.dat` |
| Bayelva | [10.1594/PANGAEA.880120](https://doi.org/10.1594/PANGAEA.880120), files also at [Zenodo record 1139714](https://zenodo.org/records/1139714) | CC BY 4.0 | `soil_lv1.zip` | unpack to `data/bayelva/soil_lv1/*.dat` |
| American River | [10.6071/M39Q2V](https://doi.org/10.6071/M39Q2V), files also at [Zenodo record 4965459](https://zenodo.org/records/4965459) | CC0 | `American_River_sensor_network_2014-2017.zip` | unpack to `data/arho/American_River_sensor_network_2014-2017/Level_1/` |
| Freiburg | [10.5281/zenodo.12732565](https://doi.org/10.5281/zenodo.12732565) | CC BY 4.0 | `Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv` | `data/freiburg/` |
| Borneo | [10.5281/zenodo.12751374](https://doi.org/10.5281/zenodo.12751374) | CC BY 4.0 | `Microclimate1319.csv` | `data/safe/` |
| Wolverton | [10.6071/M3S94T](https://doi.org/10.6071/M3S94T), files also at [Zenodo record 4998793](https://zenodo.org/records/4998793) | CC BY 4.0 | `wolverton_creek_snow_soil_data_2007_2016_level1_and_2.zip` | `data/wolverton/`, not unpacked |

From the root of the repository, with the archives in the current folder:

```bash
mkdir -p data/samoylov data/bayelva data/arho data/freiburg data/safe data/wolverton
unzip samoylov_soil_lv1.zip -d data/samoylov/soil_lv1     # soil_lv1.zip of the Samoylov record
unzip bayelva_soil_lv1.zip -d data/bayelva/soil_lv1       # soil_lv1.zip of the Bayelva record, same file name, so rename the two
unzip American_River_sensor_network_2014-2017.zip -d data/arho
mv Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv data/freiburg/
mv Microclimate1319.csv data/safe/
mv wolverton_creek_snow_soil_data_2007_2016_level1_and_2.zip data/wolverton/
```

The names `samoylov`, `bayelva`, `arho` (American River), `freiburg` and `safe` (Borneo) stand for the five networks in commands and file names. Please cite the data sources when you use their records. Their licenses apply to the data.

`python prepare_data.py` turns the files into hourly tables, selects the sensors and prints the numbers of sensors and the period of the five networks, which have to agree with the following table. The two records with real drift are taken from the same tables later.

| Name | Network | Period | Sensors | With a fixed point | Calibrated period |
|---|---|---|---|---|---|
| `samoylov` | Samoylov, soil | 2010-09-01 to 2019-03-31 | 56 | 25 | first 365 days |
| `bayelva` | Bayelva, soil | 2009-09-01 to 2017-12-31 | 20 | 12 | first 365 days |
| `arho` | American River, air | 2013-10-01 to 2017-09-30 | 36 | 36 | first 365 days |
| `freiburg` | Freiburg, air | 2022-09-01 to 2023-09-01 | 34 | 25 | first 120 days |
| `safe` | Borneo, air | 2013-06-15 to 2015-10-20 | 8 | 8 | first 182 days |
| | Bayelva profile of 1998, real drift | 1998-09-14 to 2011-12-31 | 29 | | first 475 days |
| | Samoylov, real drift | 2002-08-26 to 2019-03-31 | 32 | | first 370 days |

The rules for the selection of the sensors are in `networks.py` and in Section S-II. Only measured values are used (Level 1 of the two stations and of American River, rows marked `observed` in Freiburg), not the versions with filled gaps.

## Quick start

```bash
bash run_all.sh                  # all experiments, tables and figures with the conditions of the paper
PLATO_RUNS=1 bash run_all.sh     # short check with one realization of the drift, without tables and figures
```

The same steps can be started one by one from the folder `code`. The data must be prepared first.

```bash
cd code
python prepare_data.py           # hourly tables in cache/, prints the number of sensors of each network
python run_main_experiments.py walk samoylov
```

To apply PLATO to other readings, describe the network by a dictionary as the functions in `networks.py` do and call `plato.track`. The dictionary needs `X` (hourly readings, one row per hour and one column per sensor, NaN for gaps, in °C or % RH), `t` (hourly time stamps), `E0` (number of hours of the calibrated period at the start of the record), `cl` (integer that groups sensors by location) and the settings `networks.SOIL` or `networks.AIR` (Table S-III).

```python
import networks, plato
D = networks.samoylov()                      # X: hourly readings [hours, sensors], E0: length of the calibrated period, settings
drift, sd, tracker = plato.track(D['X'], D)  # one value per ten days and sensor
corrected = D['X'] - plato.up(drift, len(D['X']), D['block'])
```

## Conditions of the experiments

**Split.** Each record starts with the calibrated period of the table above. The plateau levels, the classifier, the comparison methods and the shrinkage factors are learned from this period, and no drift is added to it. For periods near its end, features and labels also use the readings that follow (Section S-III). All hours after the calibrated period are evaluated. `E0` in `networks.py` holds its length in hours. The settings of PLATO were chosen in the same networks with other realizations of the drift (Section V-B), and `run_transfer_experiments.py` tests settings that were chosen in another network.

**Added drift.** `networks.drift` draws six normally distributed steps joined by straight lines and scales each curve to its largest absolute value, which is 1.5 °C or 8 % RH for the shared part and a random fraction between 0.3 and 1 of 0.5 °C or 3 % RH for the individual part (`networks.AMP`). Humidity readings above 100 % RH after this step are set to 100 % RH, and the true drift is the difference between the readings after and before the addition (`common.cap`). The realizations have the numbers 201 to 210 (`common.SEEDS`). Experiments with fewer realizations use the first ones.

**Error.** `common.score` gives the root-mean-square error over all sensors and all hours after the calibrated period for one realization. Unless their captions say otherwise, tables and figures give the mean of these values over the realizations. Table II gives paired differences with 95 % confidence intervals from Student's *t* distribution. In the newest-ten-days experiment, the error is pooled over all days and realizations.

**Versions.** The relative methods and the neural networks are evaluated as they are and multiplied by a shrinkage factor from the calibrated period (`baselines.shrinkage`). The threshold rule has three versions (`baselines.rule`). `figdata.py` and `make_tables.py` select the version with the smallest mean error for each network, as stated in Sections V-C and S-IV. PLATO uses one set of settings for soil and one for air in all networks.

**Neural networks.** PRNet, STGNN, iTransformer and the VAE are defined in `baselines.py` and trained by the code from random weights with the calibrated period of each network. No pretrained weights are used. The three regression networks see 30 daily means, are trained for 1200 steps of Adam (learning rate 0.002, 64 windows per step) with random offsets of up to 1.2 times the standard drift, and the VAE is trained for 2000 steps with single days. Each network is trained from three random starting weights (0, 1, 2), and realization *n* uses the weights *n* mod 3. `run_change_training.py` trains the three regression networks twice with real changes in half of the examples.

## Experiments

Run the scripts in this order. Each one writes to `results/`. Scripts with `[network ...]` accept network names and use all networks of the experiment without them.

| Command | Realizations | Result files | Used in |
|---|---|---|---|
| `python run_main_experiments.py walk [network ...]` | 10 | `main_*.json`, `main_*_example.npz` | Table II, Tables S-VII, S-VIII and S-X, Figs. 4(a) to (c), 5(a) to (c) and 6(d) |
| `python run_main_experiments.py ageing [network ...]` | 10 | `main_*_ageing.json` | Table S-XIII |
| `python run_no_drift_experiments.py` | no drift, classifier trained 3 times | `nodrift.json` | Table II, last row |
| `python run_change_experiments.py [network ...]` | 10, smaller curve 5 | `change_*.json` | Table S-V, Fig. 3(c) |
| `python run_change_training.py [network ...]` | 6 | `changetrain_*.json` | Table S-V |
| `python run_hidden_change_experiments.py [network ...]` | 5 | `hidden_*.json` | Table S-VI |
| `python run_calibration_year_experiments.py [network ...]` | 5 | `calyear_*.json` | Table S-IX |
| `python run_size_experiments.py [network ...]` | 5 | `size_*.json` | Table S-XI, Fig. 4(d) and (e) |
| `python run_single_sensor_experiments.py [network ...]` | 5 | `single_*.json` | Table S-XII, Fig. 3(d) |
| `python run_component_experiments.py [network ...]` | 10, tripled drift 5 | `components_*.json` | Table S-XIV, Fig. 5(d) |
| `python run_classifier_analysis.py` | 3 | `classifier.json` | Table S-XV |
| `python run_failure_experiments.py [network ...]` | 5 | `failure_*.json` | Table S-XVI |
| `python run_sweep_experiments.py [network ...]` | 5 | `sweep_*.json` | Tables S-XVII to S-XIX, Fig. 6(a) to (c) |
| `python run_online_experiments.py [network ...]` | 5 | `online_*.json` | Table S-XX, Fig. 5(f) |
| `python run_sensitivity_experiments.py` | 3 | `sensitivity.json` | Table S-XXII |
| `python run_transfer_experiments.py` (after the sensitivity) | 10 | `transfer.json` | Table S-XXI, Fig. 5(e) |
| `python run_wolverton_experiments.py` | 5 | `wolverton.json` | Section S-IX |
| `python run_additional_checks.py` | 10 | `checks.json` | single values in Sections S-III, S-V and S-IX |
| `python run_samoylov_experiments.py` | real drift, 40 divisions | `samoylov.json`, `freezing_readings.npz` | Table III, Table S-XXIII, Figs. 1(c), 7(a) and 7(b) |
| `python run_bayelva_experiments.py` | real drift, 2000 samples of the sensors for the intervals | `bayelva.json`, `bayelva_estimates.npz` | Table III, Tables S-XXV and S-XXVI, Fig. 7(c) and (d) |
| `python run_american_river_experiments.py` | real drift | `american_river.json` | Table III, Table S-XXIV, Fig. 7(b) |

Trained neural networks and shrinkage factors are kept in `cache/trained/` and used again by later experiments. Keep the order of the table to obtain the values of the paper, because gaps in the Freiburg readings are filled before the training and the filled values depend slightly on the experiment that comes first. Delete the folder after a change of `baselines.py` or of the data.

## Tables and figures

```bash
cd code
python make_figure_data.py       # results/figure_data.npz and results/change_example.npz for Figs. 1 and 3(a), (b)
python make_tables.py            # tables/table_*.tex, or single tables: python make_tables.py II S-VII
python fig_problem.py            # Fig. 1 -> figures/fig_problem.pdf
python fig_method.py             # Fig. 2
python fig_change.py             # Fig. 3
python fig_results.py            # Fig. 4
python fig_mechanism.py          # Fig. 5
python fig_range.py              # Fig. 6
python fig_real.py               # Fig. 7
```

`fig_method.py` needs no data. The others need the results of all networks with all ten realizations.

## Terms in the code

| Code | Paper |
|---|---|
| stall, still | stationary period |
| calibrated epoch, `E0` | calibrated period and its length |
| block | interval of ten days |
| `recognise`, `P` | classifier, probability of a plateau |
| `ad`, physics | plausibility check |
| vote | common-shift step |
| `relock`, `reacquire` | safeguard for a single sensor |
| `T`, `T+M`, first to third | threshold rule without and with network mean, its three versions |
| shrunk | output multiplied by the shrinkage factor |

## Comparison methods and third-party material

The comparison methods in `baselines.py` were written for this study from the descriptions in the following papers and contain no code of their authors.

| Method | Based on |
|---|---|
| Consensus | Stanković et al., *Sensors* 18(11), 4027, 2018 |
| Subspace | Balzano and Nowak, Proc. IPSN, 2007 |
| Subspace SBL | Wang et al., *IEEE Sensors J.* 16(16), 2016 |
| Neighbor Kalman | Kumar et al., Proc. IEEE DCOSS, 2013; Wu and Li, *IEEE Access* 8, 2020 |
| Homogenization | Menne and Williams, *J. Climate* 22(7), 2009 |
| Seasonal matching | Wang et al., Proc. IEEE ICC, 2008 |
| PRNet | Wang et al., *IEEE Sensors J.* 17(13), 2017 |
| STGNN | Wu et al., Proc. IJCAI, 2019; Jin et al., *IEEE Trans. Pattern Anal. Mach. Intell.* 46(12), 2024 |
| iTransformer | Liu et al., Proc. ICLR, 2024 |
| VAE | Kamal Hossain et al., *IEEE Internet Things J.* 12(7), 2025 |
| Percentile rule | Popoola et al., EGUsphere preprint, 2026 |
| Threshold rule | Luethi and Phillips, *Geogr. Helv.* 71(2), 2016 |

The figures use the typeface Inter 4.0 by The Inter Project Authors (https://github.com/rsms/inter), SIL Open Font License 1.1, see `code/fonts/LICENSE.txt`.
