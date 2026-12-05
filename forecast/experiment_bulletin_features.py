"""Compare bulletin-compatible RI fallbacks using development storms to select a model."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate_guided import bulletin_rows
from experiment_fallback import counts, fit, replay, scores
from predict import HERE
from track_history import input_data

CURRENT = ["current_wind", "lat", "lon", "land_km", "season_sin", "season_cos"]
HISTORY = ["change_6", "change_12", "change_24", "land_change_6", "recent_peak_loss"]
PROFILES = {"current": CURRENT, "with_history": CURRENT + HISTORY}


def select(rows, values):
    negative = sum(int(r["ri"]) == 0 for r in rows)
    limit = int(negative * 0.0125)
    best = None
    for cut in np.r_[np.nextafter(values.max(), np.inf), np.unique(values)]:
        metrics = counts(rows, values >= cut)
        rank = (metrics["ri_storms_caught"], metrics["hits"], -metrics["false_alarms"], float(cut))
        if metrics["false_alarms"] <= limit and (best is None or rank > best[0]):
            best = rank, metrics
    rank, metrics = best
    positives = [value for row, value in zip(rows, values, strict=True) if int(row["ri"])]
    first_hit = counts(rows, values >= max(positives))
    return rank[-1], dict(metrics, development_false_alarm_limit=limit,
                          minimum_false_alarms_for_one_hit=first_hit["false_alarms"])


def run(folder):
    train = input_data({"train"})
    dev = input_data({"development"})
    profiles = {}
    models = {}
    for name, features in PROFILES.items():
        model = fit(train, features)
        model["cut"], profiles[name] = select(dev, scores(dev, model))
        models[name] = model
    # A full tie retains the first, simpler model.
    choice = max(PROFILES, key=lambda n: (profiles[n]["ri_storms_caught"],
                                          profiles[n]["hits"], -profiles[n]["false_alarms"]))
    model = models[choice]
    test = input_data({"test"})
    groups = [{r["storm_id"] for r in rows} for rows in (train, dev, test)]
    if any(groups[a] & groups[b] for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError("Overlapping storm splits")
    bulletins = list(bulletin_rows())
    with gzip.open(HERE/"release/guided_windows.csv.gz", "rt") as stream:
        saved = list(csv.DictReader(stream))
    report = dict(selected=choice, development=profiles, training_windows=len(train),
                  bulletin_coverage={f:sum(r.get(f) is not None for r in bulletins)
                                     for f in CURRENT + HISTORY},
                  historical=replay("historical", test, saved, model),
                  bulletins=replay("bulletins", bulletins, saved, model))
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in [("bulletin_fallback_model", model), ("bulletin_fallback_results", report)]:
        (folder/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
