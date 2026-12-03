"""Score a track forecast with optional, recent US-agency storm-structure observations."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from agency_history import inputs, read_history
from coastal import HERE
from observations import latest
from precision_model import logistic, tree_sum
from predict import load_model, predict

PARAMETERS = HERE / "release/structure_model.json.gz"


def load_parameters():
    with gzip.open(PARAMETERS, "rt") as stream:
        return json.load(stream)


def design(values, fit):
    z = [max(-4., min(4., ((v if v is not None else m) - m)/s))
         for v, m, s in zip(values, fit["median"], fit["scale"])]
    missing = [float(values[j] is None) for j in fit["flags"]]
    radial = [math.exp(-sum((a-b)**2 for a,b in zip(z,c))/(len(z)*.65))
              for c in fit["centers"]]
    return [1., *z, *missing, *radial]


def component_outputs(values, fit):
    x = design(values, fit)
    def dot(coef):
        return sum(a*b for a,b in zip(x,coef))
    change = dot(fit["wind"])
    # These are ranking signals; the budgeted alert cutoff is fitted separately.
    filled = [v if v is not None else m for v,m in zip(values,fit["median"])]
    tree_risk = logistic(tree_sum(fit["risk_tree"],filled))
    return change, [logistic(dot(fit["ordinal"])), logistic(dot(fit["direct"])),
                    logistic((change-27)/7), tree_risk]


def apply_candidate(base, current, values, fit):
    if values is None:
        return base
    change, signals = component_outputs(values, fit)
    old_wind, old_score, _ = base
    proposed = max(0., min(200., current+change))
    wind = old_wind + fit["wind_share"]*(proposed-old_wind)
    score = sum(a*b for a,b in zip(fit["risk_weights"],
                [*signals, old_score, logistic((old_wind-current-27)/7)]))
    return wind, score, score >= fit["cut"]


def forecast_file(observations, agency):
    with observations.open(encoding="utf-8-sig", newline="") as stream:
        ids = {(r.get("storm_id") or "").strip() for r in csv.DictReader(stream)}
        if len(ids) != 1 or "" in ids:
            raise ValueError("Supply one nonempty storm_id in the track CSV.")
        stream.seek(0)
        issue, row = latest(stream)
    with agency.open(encoding="utf-8-sig", newline="") as stream:
        history = read_history(stream).get(ids.pop(), {})
    model = load_model("track")
    values = inputs(row, history, issue, model["precision"]["motion"])
    forecast = apply_candidate(predict(model,row), row["current_wind"], values, load_parameters())
    return {"issue_utc": issue.isoformat(), "used_agency_structure": values is not None,
            "forecast_wind_kt": forecast[0], "ri_score": forecast[1], "ri_flag": forecast[2]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("agency_observations", type=Path)
    args = parser.parse_args()
    print(json.dumps(forecast_file(args.observations, args.agency_observations), indent=2))
