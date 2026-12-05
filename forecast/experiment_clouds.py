"""Historical RI replay with paired SHIPS infrared images.

Run python forecast/experiment_clouds.py SHIPS_IO_TEXT IBTRACS_NI_CSV OUTPUT_JSON
Images are timestamped, but the developmental file does not establish receipt time.
Field definitions: https://rammb-data.cira.colostate.edu/ships/data/ships_predictor_file.pdf
"""
import argparse
import csv
import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean

from experiment_bulletin_features import CURRENT, HISTORY, select
from experiment_fallback import counts, fit, scores
from experiment_shear import key, storm_mapping
from predict import HERE
from track_history import input_data


CLOUD = ["inner_temp_c", "cold_area_pct"]
CHANGE = ["inner_temp_change_3h", "cold_area_change_3h"]


def read_images(path):
    pairs = {}
    with path.open(encoding="ascii") as stream:
        for line in stream:
            tag = line[115:].split()
            if not tag:
                continue
            if tag[0] == "HEAD":
                _, day, hour, _, _, _, _, storm = line[:115].split()
                cycle = datetime.strptime(day + hour.zfill(2), "%y%m%d%H").replace(tzinfo=timezone.utc)
            elif tag[0] in {"IR00", "IRM3"}:
                # Image records have a two-column indent followed by fixed-width fields.
                cells = [line[i:i+5].strip() for i in range(10, 115, 5)]
                if any(cells[i] in {"", "9999"} for i in (0, 1, 9)):
                    continue
                offset, temp, cold = (int(cells[i]) for i in (0, 1, 9))
                hours, minutes = divmod(abs(offset), 100)
                if minutes >= 60 or not 0 <= cold <= 100:
                    raise ValueError(f"Invalid infrared record for {storm} at {cycle}")
                delta = timedelta(hours=hours, minutes=minutes)
                observed = cycle + (delta if offset >= 0 else -delta)
                image = observed, temp / 10, cold
                pair = pairs.setdefault((storm, cycle), {})
                if tag[0] in pair and image != pair[tag[0]]:
                    raise ValueError(f"Conflicting infrared records for {storm} at {cycle}")
                pair[tag[0]] = image
    return pairs


def match_pair(row, ids, pairs):
    storm, issue = key(row)
    for hours in range(6, 14):
        cycle = issue - timedelta(hours=hours)
        pair = pairs.get((ids.get(storm), cycle), {})
        if "IR00" not in pair or "IRM3" not in pair:
            continue
        latest, temp, cold = pair["IR00"]
        earlier, past_temp, past_cold = pair["IRM3"]
        interval = (latest - earlier).total_seconds() / 3600
        if not (timedelta(hours=6) <= issue-latest <= timedelta(hours=12) and 2 <= interval <= 4):
            continue
        return dict(inner_temp_c=temp, cold_area_pct=cold, inner_temp_change_3h=(temp-past_temp)*3/interval,
                    cold_area_change_3h=(cold-past_cold)*3/interval,
                    earlier_image_utc=earlier.isoformat(), latest_image_utc=latest.isoformat())


def run(ships, tracks):
    pairs, ids = read_images(ships), storm_mapping(tracks)
    matched, coverage = {}, {}
    seen = set()
    test_labels = {}
    for split in ("train", "development", "test"):
        rows = input_data({split})
        if split == "test":
            test_labels = {key(r): int(r["ri"]) for r in rows}
            if len(test_labels) != len(rows):
                raise ValueError("Duplicate test forecast")
        storms = {r["storm_id"] for r in rows}
        if seen & storms:
            raise ValueError("A storm appears in multiple data splits")
        seen.update(storms)
        matched[split] = [dict(r, **pair) for r in rows if (pair := match_pair(r, ids, pairs))]
        subset = matched[split]
        coverage[split] = dict(total=len(rows), matched=len(subset), storms=len({r["storm_id"] for r in subset}),
                               matched_ri=sum(int(r["ri"]) for r in subset))

    with gzip.open(HERE / "release/guided_windows.csv.gz", "rt") as stream:
        frozen = [r for r in csv.DictReader(stream) if r["split"] == "historical"]
    frozen_labels = {key(r): int(r["ri"]) for r in frozen}
    if len(frozen) != len(frozen_labels) or test_labels != frozen_labels:
        raise ValueError("Track rows and archived forecast labels disagree")
    test = {key(r): r for r in matched["test"]}
    base = [bool(int(r["guided_budget_flag"])) for r in frozen]
    eligible = [i for i, r in enumerate(frozen) if not r["guidance"] and key(r) in test]
    positives = {r["storm_id"] for r in frozen if int(r["ri"])}
    detected = {r["storm_id"] for r, flag in zip(frozen, base) if flag and int(r["ri"])}
    missed = sorted(positives - detected)
    report = dict(coverage=coverage, ships_sha256=hashlib.sha256(ships.read_bytes()).hexdigest(),
                  tracks_sha256=hashlib.sha256(tracks.read_bytes()).hexdigest(),
                  baseline=counts(frozen, base),
                  baseline_on_applied=counts([frozen[i] for i in eligible], [base[i] for i in eligible]),
                  wind_mae_kt=mean(abs(float(r["guided_budget_kt"])-float(r["observed"])) for r in frozen),
                  missed_storms={}, profiles={})
    for storm in missed:
        relevant = [r for r in frozen if r["storm_id"] == storm and int(r["ri"])]
        report["missed_storms"][storm] = dict(ri=len(relevant), paired=sum(key(r) in test for r in relevant),
                                              eligible=sum(key(r) in test and not r["guidance"] for r in relevant))
    subsets = {"track": [], "track_cloud": CLOUD, "track_cloud_change": CLOUD + CHANGE}
    for name, features in subsets.items():
        model = fit(matched["train"], CURRENT + HISTORY + features)
        dev = matched["development"]
        cut, metrics = select(dev, scores(dev, model))
        flags = base.copy()
        if eligible:
            decisions = scores([test[key(frozen[i])] for i in eligible], model) >= cut
            for i, decision in zip(eligible, decisions, strict=True):
                flags[i] = bool(decision)
        subset = [frozen[i] for i in eligible]
        report["profiles"][name] = dict(threshold=cut, development=metrics,
            applied=counts(subset, [flags[i] for i in eligible]), historical=counts(frozen, flags),
            additional_storms=sorted({r["storm_id"] for r, f in zip(frozen, flags) if f and int(r["ri"])} - detected))
        if name == "track_cloud_change":
            report["applied_windows"] = [
                dict(storm=frozen[i]["storm_id"], issue_utc=key(frozen[i])[1].isoformat(),
                     earlier_image_utc=test[key(frozen[i])]["earlier_image_utc"],
                     latest_image_utc=test[key(frozen[i])]["latest_image_utc"],
                     ri=int(frozen[i]["ri"]), baseline=base[i], candidate=flags[i]) for i in eligible]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ships", "tracks", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ships, args.tracks), indent=2, allow_nan=False) + "\n", encoding="utf-8")
