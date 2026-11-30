# Run ChakraSense

## Make a forecast

Install Python 3.10 or later, download and extract the project, then double-click **Start_ChakraSense.bat** on Windows. On any system, open a terminal in the extracted project folder and run:

```shell
python forecast/app.py
```

The browser opens a local form. Select **Calculate forecast** to try the included example. The example starts at 30 kt at 09:00 UTC on 16 May 2020 and predicts **43.2 kt** for 09:00 UTC the next day. Paste observations from another North Indian Ocean storm to make a new forecast. Each row needs a UTC timestamp, wind in knots (New Delhi/IMD convention used in training), latitude, longitude and distance to land in kilometres. Pressure (hPa) is optional. Provide records from the first observation to the issue time, including the exact 6-, 12- and 24-hour lags when available. The form uses the latest timestamp as the issue time. It runs offline using Python's standard library.

To explore actual historical outcomes, choose **Explore historical test storms** or open [Replay.html](Replay.html) directly in a browser. The replay includes all 876 track and 150 satellite test windows. A 24-hour wind increase of at least 30 kt counts as rapid intensification (RI). The score ranges from 0 to 1. A track score at or above 0.12 raises a flag. The satellite threshold is 0.23.

## Measured results

The same 876 track windows from 57 storms in 2020–2025 were used for each row. Within 10 kt means absolute error of at most 10 knots. The wind number and the RI measures answer different questions.

| Track forecast | Mean absolute error | Within 5 kt | Within 10 kt | RI caught / actual | False alarms | RI precision | RI average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 11.76 kt | 52.6% | 66.0% | 0 / 50 | 0 | — | 0.057 |
| Previous release | 9.05 kt | 40.1% | 65.3% | 12 / 50 | 45 | 21.1% | 0.170 |
| New track model | **8.59 kt** | **41.3%** | **68.8%** | **26 / 50** | **73** | **26.3%** | **0.266** |

The new model missed 24 RI windows and detected at least one event window in 4 of the 8 RI storms. Multiple windows can belong to one storm. Error varies by storm. Historical best-track measurements can be revised after the storm, so these scores do not establish live accuracy.

On the separate 2015 satellite test of 150 windows from 7 storms, the new candidate had 14.71 kt MAE, caught 0/13 RI windows, and produced 6 false alarms. The previous satellite model remains active (14.62 kt, 0/13, 3 false alarms). [Complete results by split and method](release/coastal_results.json)

## How the track model works

The model uses the current location and recent movement to estimate how the storm's distance from the coast may change over the next 12 and 24 hours. It uses a coarse, fixed coastline map. A robust wind-change regression learns from similar combinations of motion, current intensity and coastal conditions. A second regression learns from wind increases of 10, 20 and 30 kt using shared coefficients. The final RI score and wind forecast blend the new regressions with the previous model.

Track coefficients were fit on 2,997 windows from 250 storms through 2015. On 818 windows from 40 storms in 2016–2019, wind weights were selected by MAE. RI weights and threshold were selected by F1.5 with a false-alarm cap of 10% of non-RI development windows. The selected shares for the new estimators were 75% for wind and 50% for RI. The test period had already been reported in the previous release. It was excluded from fitting and parameter selection for this update. The satellite experiment used storm-grouped training-fold predictions to select its settings.

## Run from the terminal

```shell
python forecast/observations.py forecast/data/observations_example.csv
python forecast/predict.py track forecast/data/track_example.csv track_forecasts.csv
python forecast/predict.py satellite forecast/data/satellite_example.csv satellite_forecasts.csv
python forecast/verify.py
```

The first command derives features from raw observations. The next two score supplied feature tables. Verification checks the original prediction records and the frozen development and test comparisons for both candidates. `python forecast/evaluate_coastal.py` prints the full metrics. The datasets, feature examples, coast grid and both generations of model parameters ship with the project.

## Reproduce training

The coastal training script uses Python and NumPy with the included tables and frozen baseline predictions:

```shell
python -m pip install numpy
python forecast/train_coastal.py
python forecast/verify.py
python forecast/build_replay.py
```

The historical scikit-learn models have separate pinned dependencies in [requirements.txt](requirements.txt). Their training scripts are `forecast/train.py` and `forecast/track.py`, followed by `forecast/export_models.py`. They regenerate the baseline artifacts used by coastal training.

Track data come from [NOAA IBTrACS v04r01](https://doi.org/10.25921/82ty-9e16). Satellite inputs derive from NOAA HURSAT-B1. The regional grid is sampled every 0.5° from [Natural Earth 1:110m land](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_land.geojson), public domain. The input GeoJSON has Git blob SHA `04811d72fff2701ec67587e30ad8942675b511e3`. To rebuild the grid, run `python forecast/coast_grid.py ne_110m_land.geojson`. The forecast app accepts user-supplied observations and has no automatic weather feed. Use official meteorological advisories for weather decisions.
