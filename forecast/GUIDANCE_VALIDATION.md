# Rapid intensification and 24-hour wind

The guidance model averaged 6.41 kt of wind error on the historical benchmark. The two variants available in the browser caught 22 and 29 of the 50 rapid-intensification (RI) windows, with 15 and 27 false alarms. Neither met the joint goal of at least 25 detections and about 12–13 false alarms. The comparison counts every window, including those with missing guidance. Candidate names in the tables describe the objective used during development.

## 2020–2025 track benchmark

Earlier weather guidance was matched to 379 of 876 windows. Separate agency structure observations were available for 615.

| Candidate | RI caught | Missed | False alarms | RI storms caught | Wind MAE | Within 10 kt |
|---|---:|---:|---:|---:|---:|---:|
| Current app | 10/50 | 40 | 18 | 3/8 | 7.65 kt | 73.4% |
| Previous balanced candidate | 26/50 | 24 | 24 | 4/8 | 7.65 kt | 73.4% |
| Storm structure, joint target | 39/50 | 11 | 53 | 5/8 | 7.65 kt | 73.4% |
| Storm structure, low false alarms | 10/50 | 40 | 14 | 3/8 | 7.65 kt | 73.4% |
| Storm structure, higher detection | 35/50 | 15 | 48 | 5/8 | 7.65 kt | 73.4% |
| Guidance, joint target | 18/50 | 32 | 20 | 4/8 | 6.41 kt | 79.6% |
| Guidance, low false alarms | 29/50 | 21 | 27 | 5/8 | 6.41 kt | 79.6% |
| Guidance, higher detection | 18/50 | 32 | 20 | 4/8 | 6.41 kt | 79.6% |
| Guidance, shared false-alarm allowance | 22/50 | 28 | 15 | 5/8 | 6.41 kt | 79.6% |

## 2026 IMD bulletin replay

Earlier weather guidance was matched to 12 of 36 windows. Separate agency structure observations were available for 0.

| Candidate | RI caught | Missed | False alarms | RI storms caught | Wind MAE | Within 10 kt |
|---|---:|---:|---:|---:|---:|---:|
| Current app | 1/3 | 2 | 3 | 1/1 | 11.81 kt | 47.2% |
| Previous balanced candidate | 0/3 | 3 | 0 | 0/1 | 11.81 kt | 47.2% |
| Storm structure, joint target | 1/3 | 2 | 3 | 1/1 | 11.81 kt | 47.2% |
| Storm structure, low false alarms | 1/3 | 2 | 3 | 1/1 | 11.81 kt | 47.2% |
| Storm structure, higher detection | 1/3 | 2 | 3 | 1/1 | 11.81 kt | 47.2% |
| Guidance, joint target | 1/3 | 2 | 1 | 1/1 | 9.86 kt | 58.3% |
| Guidance, low false alarms | 1/3 | 2 | 1 | 1/1 | 9.86 kt | 58.3% |
| Guidance, higher detection | 1/3 | 2 | 1 | 1/1 | 9.86 kt | 58.3% |
| Guidance, shared false-alarm allowance | 0/3 | 3 | 1 | 0/1 | 9.86 kt | 58.3% |

The historical test includes 876 overlapping windows from 57 storms with 50 positive windows in eight storms. The smaller replay includes 36 exact 24-hour wind pairs from Arnab and Murasu. One wind range makes the RI outcome ambiguous, so 35 pairs can be scored for RI. All three definite positive windows came from Arnab. The original 2026 replay measured against the midpoint of each reported wind range. Bulletin publication delays left 18–22.5 hours from publication to verification.

## How forecasts were made

The structure candidate uses original or intensity-original US-agency observations in the NOAA IBTrACS archive. It uses wind and available pressure, eye and wind-radius observations up to the forecast origin. Missing or stale agency records use the strict app forecast. These best-track values are retrospective and can include post-storm revisions.

The guidance candidates combine ChakraSense with earlier forecasts archived by NCAR RAL and JTWC warning messages preserved by GDACS. JTWC cycles must be at least 6 hours old and dynamical model cycles at least 12 hours old. The maximum cycle age is 30 hours. Earlier forecasts are interpolated to the origin and its 24-hour target only between leads at most 12 hours apart. Conflicting entries are discarded. GTS warning messages additionally require a printed publication time at or before the origin. The A-deck archive provides model cycle times. Actual receipt is unverified for those rows. Wind levels and changes are calibrated against the IMD wind convention.

New model fitting started with storms through 2015. The 2016–2017 and 2018–2019 development forecasts used fits from earlier storm seasons. The final guidance calibrator used 812 windows with earlier guidance through 2019. The wind blend minimized absolute wind error across all development windows. Alert selection used separate joint-target, false-alarm-budget, higher-detection and two-group allowance rules. All policy choices used development outcomes. The existing baseline and the 2020–2025 benchmark had been studied in previous releases. No coefficients or cutoffs in this experiment use the 2020–2025 or 2026 labels.

The project provides retrospective evidence. Performance on forecasts logged before a storm outcome is known remains unmeasured. Use official IMD advisories for cyclone decisions.

## Reproduce or run

To try the comparison in the browser, open **Start_ChakraSense.bat**, select **Try the Amphan example with an earlier wind forecast**, and press **Calculate forecast**. The two experimental alerts appear alongside the standard forecast. The example uses the 06:00 UTC NVGM cycle on 16 May 2020 and track observations through 18:00 UTC. It runs offline. [Original Amphan forecast cycle](https://hurricanes.ral.ucar.edu/repository/data/adecks_open/2020/aio012020.dat)

```shell
python forecast/guided_forecast.py forecast/data/guided_track_example.csv --guidance forecast/data/prior_forecast_example.csv --policy allocated
```

The full historical verification requires the two supplemental tables. Download **historical-intensity-guidance** from the linked collection run and extract `guidance.csv.gz` and `advisories.csv.gz` into `forecast/data`. The same archive contains source URLs and records of missing coverage. To rebuild the input tables after the archived download expires, run the two collection scripts below from the project root. This takes internet access. Public agencies may revise their archives. [Frozen input archive](https://github.com/ujjwal1234ld-glitch/ChakraSense/actions/runs/46930962487)

```shell
python forecast/collect_guidance.py forecast/data
python forecast/collect_advisories.py forecast/data
python forecast/evaluate_guided.py
```

For other inputs, supply a track observation CSV with one storm ID and use `--guidance previous_forecasts.csv` instead of `--archive`. Use only forecasts already in hand at the observation time. The guidance columns are `storm_id,time,aid,cycle,wind_at_origin_kt,wind_at_target_kt`. Include `published_utc` when available. Times need a UTC offset. Both winds must come from the same prior forecast cycle. Each pair describes its estimate for the observation time and the time 24 hours later. The optional `--policy` argument accepts `joint`, `budget`, `detection` and `allocated`.

For the structure-only candidate, run `python forecast/structure_ri.py track.csv agency.csv`. The agency CSV requires `storm_id,time,wind` with optional `pressure,rmw,roci,poci,eye,r34,r50,asym34`. Use knots for wind, hPa for pressure and nautical miles for radii. Retraining uses NumPy with `python forecast/train_structure.py` and `python forecast/train_guided.py`.

[Scores](release/guided_results.json) | [Per-window forecasts](release/guided_windows.csv.gz) | [Frozen input archive and source manifests](https://github.com/ujjwal1234ld-glitch/ChakraSense/actions/runs/46930962487) | [Earlier benchmarks](JOINT_VALIDATION.md)
