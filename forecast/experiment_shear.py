"""Retrospective SHIPS zero-hour shear ablation on identical historical cases.

Usage: python forecast/experiment_shear.py SHIPS_IO_TEXT IBTRACS_NI_CSV OUTPUT_JSON
Add --with-humidity to compare shear alone against shear plus midlevel humidity.
The SHIPS developmental archive has no per-record receipt time. A lag is not proof
of availability in operations. Never use positive forecast-hour analysis fields.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from experiment_bulletin_features import CURRENT, HISTORY, select
from experiment_fallback import counts, fit, scores
from evaluate_guided import bulletin_rows
from observations import timestamp
from predict import HERE
from track_history import input_data


def storm_mapping(path):
    pairs = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row["USA_ATCF_ID"].strip()
            if re.fullmatch(r"IO\d{6}", code):
                pairs[row["SID"]].add(code)
    uses = Counter(c for values in pairs.values() for c in values)
    return {sid:next(iter(codes)) for sid,codes in pairs.items()
            if len(codes)==1 and uses[next(iter(codes))]==1}


def read_predictor(path, field_name):
    if field_name not in {"SHRD", "RHMD"}:
        raise ValueError(f"Unsupported SHIPS predictor {field_name}")
    lookup = {}
    origin = zero = None
    with path.open(encoding="ascii") as stream:
        for line in stream:
            field = line[115:].strip().split()
            if not field:
                continue
            if field[0]=="HEAD":
                _, day, hour, _, _, _, _, code = line[:115].split()
                origin = code, datetime.strptime(day+hour.zfill(2), "%y%m%d%H").replace(tzinfo=timezone.utc)
                zero = None
            elif field[0]=="TIME":
                zero = [int(v) for v in line[:115].split()].index(0)
            elif field[0]==field_name and origin and zero is not None:
                # Fixed-width columns: whitespace splitting shifts the leading blank lags.
                raw = line[5*zero:5*(zero+1)].strip()
                if raw and 0 <= int(raw) < 9999:
                    value = int(raw)/10 if field_name == "SHRD" else int(raw)
                    if field_name == "RHMD" and value > 100:
                        raise ValueError(f"Invalid relative humidity at {origin}")
                    if origin in lookup and lookup[origin] != value:
                        raise ValueError(f"Conflicting {field_name} at {origin}")
                    lookup[origin] = value
    if not lookup:
        raise ValueError(f"No zero-hour {field_name} records found")
    return lookup


def read_shear(path):
    return read_predictor(path, "SHRD")


def key(row):
    return row["storm_id"],timestamp(row["time"])


def missed_storm_sensitivity(model, cut, frozen, test_rows):
    """Can the frozen fallback flag a missed storm for any nonnegative shear?"""
    positives = {r["storm_id"] for r in frozen if int(r["ri"])}
    caught = {r["storm_id"] for r in frozen if int(r["ri"]) and int(r["guided_budget_flag"])}
    target = positives - caught
    observations = {key(r): r for r in test_rows}
    with (HERE / "data/missed_storm_bulletins.csv").open(newline="", encoding="utf-8") as stream:
        bulletins = list(csv.DictReader(stream))
    # The shear contribution is linear between the median and clipping points,
    # and constant beyond the upper clipping point. These include all extrema.
    index = model["features"].index("shear_kt")
    center, scale = model["center"][index], model["scale"][index]
    knots = sorted({0.0, *(max(0.0, center + z * scale) for z in (-4, 0, 4))})
    cases = []
    summary = dict(windows=0, actual_ri=0, baseline_false_alarms=0,
                   ri_eligible=0, ri_can_alert=0, non_ri_eligible=0, non_ri_can_alert=0)
    for row in frozen:
        if row["storm_id"] not in target:
            continue
        sid, issue = key(row)
        observation = observations[(sid, issue)]
        if int(observation["ri"]) != int(row["ri"]):
            raise ValueError(f"RI label mismatch for {sid} at {issue}")
        positive = int(row["ri"]) == 1
        summary["windows"] += 1
        summary["actual_ri"] += int(positive)
        summary["baseline_false_alarms"] += int(not positive and int(row["guided_budget_flag"]))
        case = dict(storm=sid, issue_utc=issue.isoformat(),
                    guidance=row["guidance"], actual_ri=positive)
        eligible = [b for b in bulletins if b["storm_id"] == sid
                    and timestamp(b["issued_utc"]) <= issue
                    and timedelta(hours=6) <= issue - timestamp(b["observed_utc"]) <= timedelta(hours=12)]
        if eligible:
            latest = max(eligible, key=lambda b: timestamp(b["observed_utc"]))
            case["bulletin_issued_utc"] = latest["issued_utc"]
            case["shear_description"] = latest["shear_description"] or None
        if not row["guidance"]:
            margins = scores([dict(observation, shear_kt=v) for v in knots], model) - cut
            possible = bool(max(margins) >= 0)
            case.update(min_margin=float(min(margins)), max_margin=float(max(margins)),
                        can_alert=possible)
            group = "ri" if positive else "non_ri"
            summary[group + "_eligible"] += 1
            summary[group + "_can_alert"] += int(possible)
        cases.append(case)
    return dict(shear_breakpoints_kt=knots, summary=summary, cases=cases)


def pilot(model, cut, saved):
    with (HERE/"data/imd_shear_pilot.csv").open(newline="") as stream:
        sources = list(csv.DictReader(stream))
    obs = {key(r):r for r in bulletin_rows()}
    eligible, flags = [], []
    uncertain = 0
    for r in saved:
        if r["split"] != "bulletins" or r["guidance"]:
            continue
        sid, issue = key(r)
        earlier = [s for s in sources if s["storm"] == sid and timestamp(s["published_utc"]) <= issue
                   and timedelta(hours=6) <= issue-timestamp(s["observed_utc"]) <= timedelta(hours=12)]
        if not earlier:
            continue
        latest = max(earlier,key=lambda s:timestamp(s["observed_utc"]))
        low, high = float(latest["low_kt"]), float(latest["high_kt"])
        values = [low,(low+high)/2,high]
        decisions = scores([dict(obs[key(r)],shear_kt=v) for v in values],model) >= cut
        eligible.append(r)
        flags.append(bool(decisions[1]))
        uncertain += int(any(decisions != decisions[1]))
    return dict(candidate=counts(eligible,flags),
                baseline=counts(eligible,[int(r["guided_budget_flag"]) for r in eligible]),
                endpoint_disagreements=uncertain, source_bulletins=len(sources))


def run(ships, tracks, with_humidity=False):
    lookup, ids = read_shear(ships), storm_mapping(tracks)
    humidity = read_predictor(ships, "RHMD") if with_humidity else {}
    splits = {}
    coverage = {}
    seen = set()
    for split in ("train","development","test"):
        all_rows = input_data({split})
        if split == "test":
            full_test = all_rows
        storms = {row["storm_id"] for row in all_rows}
        if seen & storms:
            raise ValueError("Storm split overlap")
        seen.update(storms)
        matched = []
        for row in all_rows:
            sid,issue = key(row)
            # Latest analysis at least 6 hours old, no more than 12 hours old.
            for age in range(6,13):
                cycle = (ids.get(sid), issue-timedelta(hours=age))
                shear = lookup.get(cycle)
                if shear is not None and (not with_humidity or cycle in humidity):
                    row["shear_kt"] = shear
                    if with_humidity:
                        row["humidity_pct"] = humidity[cycle]
                    matched.append(row)
                    break
        splits[split] = matched
        coverage[split] = dict(total=len(all_rows), matched=len(matched),
                               matched_ri=sum(int(r["ri"]) for r in matched),
                               matched_storms=len({r["storm_id"] for r in matched}))
    with gzip.open(HERE/"release/guided_windows.csv.gz","rt") as stream:
        saved = list(csv.DictReader(stream))
        frozen = [r for r in saved if r["split"]=="historical"]
    if len({key(r) for r in frozen})!=coverage["test"]["total"]:
        raise ValueError("Historical benchmark mismatch")
    report = dict(coverage=coverage, ships_sha256=hashlib.sha256(ships.read_bytes()).hexdigest(),
                  ibtracs_sha256=hashlib.sha256(tracks.read_bytes()).hexdigest())
    profiles = [("control", []), ("with_shear", ["shear_kt"])]
    if with_humidity:
        profiles = [("with_shear", ["shear_kt"]), ("with_shear_humidity", ["shear_kt", "humidity_pct"])]
    for name, extra in profiles:
        model = fit(splits["train"],CURRENT+HISTORY+extra)
        cut, development = select(splits["development"],scores(splits["development"],model))
        test = splits["test"]
        predictions = dict(zip(map(key,test),scores(test,model)>=cut,strict=True))
        applied = [r for r in frozen if not r["guidance"] and key(r) in predictions]
        candidate = [predictions[key(r)] if not r["guidance"] and key(r) in predictions
                     else int(r["guided_budget_flag"]) for r in frozen]
        report[name] = dict(development=development, threshold=cut,
                            eligible_baseline=counts(applied,[int(r["guided_budget_flag"]) for r in applied]),
                            eligible_candidate=counts(applied,[predictions[key(r)] for r in applied]),
                            all_historical=counts(frozen,candidate))
        if with_humidity:
            missed_ids = {r["storm_id"] for r in frozen if int(r["ri"])} - {
                r["storm_id"] for r in frozen if int(r["ri"]) and int(r["guided_budget_flag"])}
            missed = [r for r in applied if r["storm_id"] in missed_ids]
            report[name]["eligible_on_missed_storms"] = counts(missed, [predictions[key(r)] for r in missed])
        elif extra:
            report["issued_shear_pilot"] = pilot(model,cut,saved)
            report["missed_storm_sensitivity"] = missed_storm_sensitivity(
                model, cut, frozen, full_test)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ships","tracks","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--with-humidity", action="store_true")
    args = parser.parse_args()
    result = json.dumps(run(args.ships,args.tracks,args.with_humidity),indent=2,allow_nan=False)
    args.output.write_text(result+"\n",encoding="utf-8")
    print(result)
