# Run ChakraSense

[New wind and RI comparison, browser example and verification](GUIDANCE_VALIDATION.md)

[2026 bulletin replay, RI comparisons and prospective logging](JOINT_VALIDATION.md)

## Make a forecast

Install Python 3.10 or later, download and extract the project, then double-click **Start_ChakraSense.bat** on Windows. On any system, open a terminal in the extracted project folder and run:

```shell
python forecast/app.py
```

The browser opens a local form. Select **Calculate forecast** to try the included example. The example starts at 30 kt at 09:00 UTC on 16 May 2020 and predicts **51.0 kt** for 09:00 UTC the next day. Paste observations from another North Indian Ocean storm to make a new forecast. Each row needs a UTC timestamp, wind in knots (New Delhi/IMD convention used in training), latitude, longitude and distance to land in kilometres. Pressure (hPa) is optional. Provide records from the first observation to the issue time, including the exact 6-, 12- and 24-hour lags when available. The form uses the latest timestamp as the issue time. It runs offline using Python's standard library.

To explore actual historical outcomes, choose **Explore historical test storms** or open [Replay.html](Replay.html) directly in a browser. The replay includes all 876 track and 150 satellite test windows. A 24-hour wind increase of at least 30 kt counts as rapid intensification (RI). The score ranges from 0 to 1. The track model chooses its alert threshold for the available input columns. The app shows the threshold beside the score. The satellite threshold is 0.23.

## Measured results

Each row covers the same 876 forecast windows from 57 storms in 2020–2025. A wind forecast counts as within 10 kt when its absolute error is at most 10 kt. False alarms count forecast windows; several can belong to one storm.

| Track forecast | Mean absolute error | Within 10 kt | RI caught / actual | RI missed | False alarms | Precision of RI alerts |
|---|---:|---:|---:|---:|---:|---:|
| Previous coastal model | 8.59 kt | 68.8% | 26 / 50 | 24 | 73 | 26.3% |
| Updated model with available agency observations | **7.65 kt** | **73.4%** | **10 / 50** | **40** | **18** | **35.7%** |
| Updated model with basic storm history only | 8.59 kt | 68.8% | 11 / 50 | 39 | 15 | 42.3% |
| Updated model with legacy prepared columns only | 8.59 kt | 68.8% | 6 / 50 | 44 | 16 | 27.3% |

The stricter alert caught at least one RI window in 3 of 8 RI storms. The previous coastal model caught at least one in 4. The new model achieved the requested wind tolerance on historical data with agency inputs. Its 18 false alarms exceed the goal of 12–13. Its average error is 0.65 kt above the 7 kt target. Historical best-track measurements may be revised. Live performance has not been measured. [Full comparison, including development results](release/precision_results.json)

On the separate 2015 satellite test of 150 windows from 7 storms, the new candidate had 14.71 kt MAE, caught 0/13 RI windows, and produced 6 false alarms. The previous satellite model remains active (14.62 kt, 0/13, 3 false alarms). [Complete results by split and method](release/coastal_results.json)

## How the track model works

The new model estimates the next 24 hours of storm motion from recent changes in position, season, location and current wind. It compares that path with the coastline. Recent changes in wind, position and optional second-agency observations help estimate tomorrow’s wind. Candidate models include robust regressions and boosted trees. The deployed wind estimate with additional observations uses the regression selected by development mean absolute error.

The regressions and trees were trained on 2,997 windows from 250 storms through 2015. Each training storm received a projected track from a motion model fitted on other storms. Blends and alert thresholds were chosen on 818 later windows from 40 separate storms in 2016–2019. The alert rule allowed up to 1.5% of the non-RI development windows to raise false flags, then selected the blend that detected the most RI windows. It produced 11 false alarms on development. The later 876-window benchmark was already known from the previous release. No test rows entered fitting, blend selection or threshold selection. The frozen settings were applied directly to 2020–2025.

An old prepared CSV still works. The model recognizes summaries, basic timestamped history, and history with extra agency measurements. It chooses the appropriate wind blend and alert rule automatically. The improved wind figures above require the extra agency fields. The included raw example has these columns:

| Optional field | Measurement |
|---|---|
| us_wind | US agency maximum sustained wind, knots (1-minute convention) |
| us_pressure | US agency central pressure, hPa |
| us_rmw | Radius of maximum wind, nautical miles |
| us_r34 | Average of all four 34-kt wind radii, nautical miles |
| imd_ci | New Delhi agency current intensity number |
| imd_dp | New Delhi agency pressure deficit, hPa |

Supply observed values at their own timestamp, leaving unknown fields blank. Older measurements may be used for up to six hours. When rebuilding the included archive, the extractor accepts original agency position/intensity flags for wind and pressure and requires original agency reports for the structural fields. [NOAA column definitions](https://www.ncei.noaa.gov/sites/default/files/2025-09/IBTrACS_v04r01_column_documentation.pdf)

## Run from the terminal

```shell
python forecast/observations.py forecast/data/observations_example.csv
python forecast/predict.py track forecast/data/track_example.csv track_forecasts.csv
python forecast/predict.py satellite forecast/data/satellite_example.csv satellite_forecasts.csv
python forecast/verify.py
```

The first command derives features from raw observations. The next two score supplied feature tables. Verification checks the original prediction records and the frozen development and test comparisons for both candidates. `python forecast/evaluate_coastal.py` prints the full metrics. The datasets, feature examples, coast grid and both generations of model parameters ship with the project.

## Reproduce training

The track training scripts use Python and NumPy with the included tables and frozen baseline predictions:

```shell
python -m pip install numpy
python forecast/train_coastal.py
python forecast/train_precision.py
python forecast/verify.py
python forecast/build_replay.py
```

The full dated histories are included in `data/track_history.csv.gz`. Rebuild them from the matching NOAA North Indian Ocean archive with `python forecast/prepare_histories.py path/to/ibtracs.NI.list.v04r01.csv`. The original snapshot SHA-256 is `56e080f34cd6b4e7308e95b095e9c1d8356d31c930b413dba07dda53e04f6253`. Run `python forecast/evaluate_precision.py` for the updated comparison.

The historical scikit-learn models have separate pinned dependencies in [requirements.txt](requirements.txt). Their training scripts are `forecast/train.py` and `forecast/track.py`, followed by `forecast/export_models.py`. They regenerate the baseline artifacts used by coastal training.

Track data come from [NOAA IBTrACS v04r01](https://doi.org/10.25921/82ty-9e16). Satellite inputs derive from NOAA HURSAT-B1. The regional grid is sampled every 0.5° from [Natural Earth 1:110m land](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_land.geojson), public domain. The input GeoJSON has Git blob SHA `04811d72fff2701ec67587e30ad8942675b511e3`. To rebuild the grid, run `python forecast/coast_grid.py ne_110m_land.geojson`. The forecast app accepts user-supplied observations and has no automatic weather feed. Use official meteorological advisories for weather decisions.
