"""Train and replay an experimental observation-only RI fallback using NumPy.

Run python forecast/experiment_fallback.py OUTPUT_FOLDER from the project root.
Uses the released per-window records for guidance availability and baseline forecasts.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate_guided import bulletin_rows
from observations import timestamp
from predict import HERE
from track_history import input_data

FEATURES = """current_wind current_pressure lat lon land_km change_6 change_12 change_24
pressure_change_12 recent_peak_loss land_change_6 season_sin season_cos wind_delta_3
wind_delta_9 wind_delta_18 us_wind us_delta_12 imd_ci ci_delta_12 us_rmw us_pressure
us_r34 imd_dp""".split()


def matrix(rows, features):
    return np.array([[float(row[k]) if row.get(k) not in (None, "") else np.nan
                      for k in features] for row in rows])


def design(x, params):
    center = np.array(params["center"])
    z = np.clip((np.where(np.isnan(x), center, x) - center) / params["scale"], -4, 4)
    return np.column_stack([np.ones(len(x)), z, np.maximum(z, 0), np.isnan(x)])


def fit(rows, features=FEATURES):
    x = matrix(rows, features)
    center = np.nan_to_num(np.nanmedian(x, axis=0))
    scale = np.nanstd(x, axis=0)
    params = dict(features=features, center=center.tolist(),
                  scale=np.where(scale > 0, scale, 1).tolist())
    a = design(x, params)
    y = np.array([int(row["ri"]) for row in rows])
    weights = np.zeros(a.shape[1])
    penalty = 8 * np.eye(len(weights))
    penalty[0, 0] = 0.001
    for _ in range(40):
        probs = 1 / (1 + np.exp(-np.clip(a @ weights, -40, 40)))
        step = np.linalg.solve(a.T @ ((probs * (1-probs))[:, None] * a) + penalty,
                               a.T @ (y-probs) - penalty @ weights)
        weights += step
        if np.max(np.abs(step)) < 1e-7:
            break
    params["weights"] = weights.tolist()
    return params


def scores(rows, model):
    return design(matrix(rows, model["features"]), model) @ model["weights"]


def select_cut(rows, model):
    # Every development row is simulated with guidance absent. Allow at most
    # 1.25 false alarms per 100 negative windows before rollout to missing inputs.
    s = scores(rows, model)
    y = np.array([int(row["ri"]) for row in rows], dtype=bool)
    budget = int(0.0125 * sum(~y))
    choices = []
    for cut in np.r_[np.nextafter(s.max(), np.inf), np.unique(s)]:
        flags = s >= cut
        hits, false = int(sum(flags & y)), int(sum(flags & ~y))
        if false <= budget:
            choices.append((hits, -false, float(cut)))
    hits, negative_false, cut = max(choices)
    return cut, dict(windows=len(rows), positives=int(sum(y)), hits=hits,
                     false_alarms=-negative_false, false_alarm_budget=budget)


def counts(rows, flags):
    hits = misses = false = 0
    storms = set()
    for row, flag in zip(rows, flags, strict=True):
        if row["ri"] == "":
            continue
        positive = int(row["ri"]) == 1
        if positive and flag:
            hits += 1
            storms.add(row["storm_id"])
        misses += int(positive and not flag)
        false += int(not positive and flag)
    return dict(windows=len(rows), hits=hits, misses=misses, false_alarms=false,
                ri_storms_caught=len(storms))


def replay(split, observations, saved, model):
    lookup = {(row["storm_id"],timestamp(row["time"])): row for row in observations}
    rows = [r for r in saved if r["split"] == split]
    keys = [(r["storm_id"],timestamp(r["time"])) for r in rows]
    if len(set(keys)) != len(rows) or set(keys) != lookup.keys():
        raise ValueError("Replay origins differ from frozen windows")
    replacement = scores([lookup[k] for k in keys], model) >= model["cut"]
    result = {}
    for policy in ("budget", "allocated"):
        prefix = "guided_" + policy
        base = [bool(int(r[prefix+"_flag"])) for r in rows]
        flags = [original if r["guidance"] else bool(new)
                 for r, original, new in zip(rows, base, replacement, strict=True)]
        errors = [abs(float(r[prefix+"_kt"]) - float(r["observed"])) for r in rows]
        result[policy] = dict(baseline=counts(rows, base), candidate=counts(rows, flags),
                              frozen_wind_mae=float(np.mean(errors)))
    absent = [(r,bool(flag)) for r,flag in zip(rows,replacement,strict=True) if not r["guidance"]]
    result["missing_guidance_candidate"] = counts([r for r,_ in absent], [flag for _,flag in absent])
    return result


def main(folder):
    train = input_data({"train"})
    development = input_data({"development"})
    model = fit(train)
    model["cut"], dev = select_cut(development, model)
    historical = input_data({"test"})
    groups = [{r["storm_id"] for r in rows} for rows in (train,development,historical)]
    if any(groups[i] & groups[j] for i,j in ((0,1),(1,2),(0,2))):
        raise ValueError("Storm overlap between evaluation periods")
    with gzip.open(HERE/"release/guided_windows.csv.gz","rt") as stream:
        saved = list(csv.DictReader(stream))
    report = dict(training_windows=len(train), development=dev,
                  historical=replay("historical",historical,saved,model),
                  bulletins=replay("bulletins",list(bulletin_rows()),saved,model))
    folder.mkdir(exist_ok=True, parents=True)
    for name, data in [("fallback_model",model),("fallback_results",report)]:
        (folder/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
