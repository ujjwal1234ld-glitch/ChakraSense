# Wind and rapid intensification validation

The experimental alert recovered detections on the old benchmark, then missed every definite RI event in a separate two-storm bulletin replay. The existing strict rule remains the one shown by the application. The new candidate is available for evaluation and for logging experimental forecasts before their outcomes are available. A below-threshold score gives no assurance that a storm will stay weak.

## Compare the same 876 historical windows

All rows use 57 North Indian Ocean test storms from 2020–2025. Each RI window has a wind increase of at least 30 kt in 24 hours. The windows overlap. Several hits may come from the same cyclone.

| Model or candidate | Mean wind error | Wind within 10 kt | RI caught / 50 | Missed | False alarms |
|---|---:|---:|---:|---:|---:|
| Earlier sensitive model | 8.59 kt | 68.8% | 26 | 24 | 73 |
| Current model and strict alert | 7.65 kt | 73.4% | 10 | 40 | 18 |
| Experimental balanced alert | 7.65 kt | 73.4% | 26 | 24 | 24 |
| Experimental recall-first alert | 7.65 kt | 73.4% | 33 | 17 | 50 |
| Experimental low-noise alert | 7.65 kt | 73.4% | 9 | 41 | 13 |

The experimental rules retain the current wind forecast. The threshold and predictor mixture were chosen using 2016–2019 development storms. The new classifier was trained on storms through 2015 to predict wind change and several intensification thresholds, with less weight on longer storms. Candidate inputs also included the previous RI scores and the model's predicted wind change. Development selected a balanced mixture of the existing strict RI score, predicted wind-change signal and a regression RI score. It assigned zero weight to the new neural network in the balanced option. The recall-first rule used the neural network. This distinction matters when attributing the gains.

None of these rules combined at least 26 historical detections with 18 or fewer false alarms. The 876-window benchmark has been used in earlier releases. Skills on independent storms can differ. [Full historical metrics](release/joint_comparison.json)

## Replaying 2026 operational bulletins

The separate replay used dated India Meteorological Department bulletins for Arnab and Murasu. For each origin, only measurements observed by that time and published by the issue bulletin's release were used. The target was the reported wind exactly 24 hours after the measurement. Publication delays left 18 to 22.5 hours to the target. The archive contains 54 records and produces 36 exact-time pairs (16 for Arnab and 20 for Murasu). These two named storms provide a selected case study. They do not establish basin-wide accuracy.

The inputs included position, observed sustained wind and central pressure when available. Approximate distance to land was computed from the fixed coastline grid. The supplemental agency fields used in the full historical benchmark were left blank. An exact sustained wind in knots was used where available. When a national bulletin only supplied a range in km/h, wind error was measured against its midpoint after conversion to knots. A case received an RI label only if the start and end ranges established whether the 30 kt threshold was crossed. One ambiguous case was omitted from RI scoring and retained for wind scoring.

| Alert | Wind error vs reported midpoint | Within 10 kt | Definite RI caught / 3 | Missed | False alarms |
|---|---:|---:|---:|---:|---:|
| Earlier sensitive | 11.81 kt | 47.2% | 1 | 2 | 12 |
| Current strict | 11.81 kt | 47.2% | 1 | 2 | 3 |
| Experimental balanced | 11.81 kt | 47.2% | 0 | 3 | 0 |
| Experimental recall-first | 11.81 kt | 47.2% | 1 | 2 | 8 |
| Experimental low-noise | 11.81 kt | 47.2% | 0 | 3 | 2 |

All three definite positive windows were in Arnab. On the 21 windows where both an explicit 24-hour IMD wind range and a later observation were available, IMD guidance averaged 6.50 kt error versus 10.86 kt for ChakraSense. The official forecast was compared after scoring and never used as a model input. The case outcomes were read after the candidate rules were frozen. This is a retrospective reconstruction with operational bulletins, and actual receipt time may differ from the printed issue time. [Source bulletin URLs and measurements](data/imd_bulletins_2026.csv) · [Per-window results and lead times](release/bulletin_evaluation.json)

## Run the comparison

From the project root, these commands use the released parameters:

```shell
python forecast/joint_ri.py test
python forecast/evaluate_bulletins.py
python forecast/verify.py
```

Optional retraining uses NumPy: `python forecast/joint_ri.py train`. The experimental parameters are kept in their own file.

## Log prospective forecasts

The local research log records the current strict alert and experimental balanced alert for the same wind forecast. It stores the submitted CSV, machine UTC time, model and input fingerprints. It refuses a forecast if its target time has passed. It also rejects duplicate entries and outcome entries for the wrong storm or time. A local SQLite file is editable outside the CLI, so the log is not an independently audited record.

1. Put observations for one storm in a CSV using the observation example's column names. Include the same nonempty `storm_id` in every row. Ensure all inputs were available by the publication time you supply.
2. Run `python forecast/shadow.py record observations.csv --released "<bulletin-publication-time-with-UTC-offset>" --source "<bulletin-URL>"`. Use the actual timestamp and URL. The historical example file is deliberately too old to log as a current forecast.
3. When the observation for the exact valid time becomes available, run `python forecast/shadow.py verify "<storm_id>" "<valid-time-with-UTC-offset>" <observed-wind-kt> --source "<verification-bulletin-URL>"`.
4. Run `python forecast/shadow.py report` to see pending and verified counts, wind errors, and the confusion matrix for each model version. By default the log is stored in `shadow.sqlite` in your current folder. Issue consecutive eligible forecasts and verify misses and quiet periods as well as hits.

No prospective forecasts have been claimed in this release. Use official IMD advisories for weather decisions.
