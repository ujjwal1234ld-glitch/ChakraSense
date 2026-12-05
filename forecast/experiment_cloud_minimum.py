"""Test lagged minimum cloud-top temperature for 24-hour RI.

Run python forecast/experiment_cloud_minimum.py OUTPUT_JSON.
HURSAT minima refer to a storm-centred image. IMD reports minima over the cloud
region described in each bulletin. The IMD replay is a cross-source pilot.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from evaluate_guided import bulletin_rows
from experiment_bulletin_features import select
from experiment_fallback import counts, fit, scores
from experiment_shear import key
from observations import timestamp
from predict import HERE


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def hursat():
    rows = read_csv(HERE / "data/samples.csv")
    images = {}
    storm_splits = {}
    for row in rows:
        sid, time = key(row)
        if (sid, time) in images or storm_splits.setdefault(sid, row["split"]) != row["split"]:
            raise ValueError("Duplicate image or storm assigned to multiple splits")
        images[sid, time] = dict(minimum_c=float(row["IR_min"]) - 273.15,
                                 cold_fraction=float(row["core_cold_fraction"]),
                                 contrast_k=float(row["IR_core_contrast"]),
                                 change_6h_k=float(row["IR_core_change_6h"]))
    matched = defaultdict(list)
    for row in rows:
        sid, time = key(row)
        for age in range(6, 13):
            previous = sid, time - timedelta(hours=age)
            if previous in images:
                matched[row["split"]].append(dict(row, **images[previous]))
                break
    return matched


def pilot_cases():
    bulletins = defaultdict(dict)
    for row in read_csv(HERE / "data/imd_cloud_minima.csv"):
        when = timestamp(row["analysis_utc"])
        reported = timestamp(row["issued_utc"])
        low, high = float(row["min_c_low"]), float(row["min_c_high"])
        storm = bulletins[row["storm_id"]]
        if when > reported or when in storm or not -120 <= low <= high <= 55:
            raise ValueError(f"Invalid bulletin {row}")
        storm[when] = reported, low, high
    observations = {key(r): r for r in read_csv(HERE / "data/track_samples.csv") if r["split"] == "test"}
    observations.update({key(r): r for r in bulletin_rows()})
    cases = []
    with gzip.open(HERE / "release/guided_windows.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            sid, issue = key(row)
            if sid not in bulletins or row["ri"] == "":
                continue
            # For the live-bulletin benchmark use the nominal origin as the
            # cutoff, even when the surface wind bulletin was published later.
            available = [(t, report) for t, report in bulletins[sid].items()
                         if timedelta(hours=6) <= issue-t <= timedelta(hours=12) and report[0] <= issue]
            if available:
                t, (published, low, high) = max(available)
                observation = observations[sid, issue]
                if int(row["ri"]) != int(observation["ri"]):
                    raise ValueError("Reference label mismatch")
                cases.append(dict(storm_id=sid, time=issue.isoformat(), ri=int(row["ri"]),
                                  current_wind=float(observation["current_wind"]), guidance=row["guidance"],
                                  baseline=bool(int(row["guided_budget_flag"])), split=row["split"],
                                  analysis=t.isoformat(), issued=published.isoformat(), low=low, high=high))
    return cases


def interval_decision(case, model, cut):
    values = [case["low"], case["high"]]
    if "minimum_c" in model["features"]:
        column = model["features"].index("minimum_c")
        center, scale = model["center"][column], model["scale"][column]
        # The logit is piecewise linear, with a hinge and two clipping points.
        values.extend(x for x in (center-4*scale, center, center+4*scale) if case["low"] < x < case["high"])
    flags = scores([dict(case, minimum_c=x) for x in values], model) >= cut
    return bool(flags[0]) if all(flags == flags[0]) else None


def run():
    split = hursat()
    cases = pilot_cases()
    report = dict(coverage={k: dict(windows=len(v), storms=len({r["storm_id"] for r in v}),
                                    ri=sum(int(r["ri"]) for r in v)) for k, v in split.items()},
                  cases=cases, profiles={})
    eligible = [r for r in cases if not r["guidance"]]
    profiles = {"wind": ["current_wind"], "wind_and_cloud": ["current_wind", "minimum_c"],
                "cloud_structure": ["current_wind", "minimum_c", "cold_fraction", "contrast_k", "change_6h_k"]}
    for name, features in profiles.items():
        model = fit(split["train"], features)
        dev = split["development"]
        cut, development = select(dev, scores(dev, model))
        test = split["test"]
        report["profiles"][name] = dict(development=development, threshold=cut, model=model,
                                        satellite_test=counts(test, scores(test, model) >= cut))
        if name == "cloud_structure":
            continue  # Bulletins do not measure these storm-centred quantities.
        for row in cases:
            row[name] = interval_decision(row, model, cut)
        stats = {}
        for benchmark in ("historical", "bulletins"):
            subset = [r for r in eligible if r["split"] == benchmark]
            stats[benchmark] = dict(baseline=counts(subset, [r["baseline"] for r in subset]),
                candidate=counts(subset, [r["baseline"] if r[name] is None else r[name] for r in subset]),
                ambiguous=sum(r[name] is None for r in subset))
        report["profiles"][name]["bulletin_pilot"] = stats
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
