"""Audit frozen browser forecasts. Run python forecast/audit_guidance.py OUTPUT_DIRECTORY."""
import argparse
import csv
import gzip
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit():
    history = {(r["storm_id"], date(r["time"])): r for r in
               load_rows(HERE / "data/track_samples.csv") if r["split"] == "test"}
    bulletins = {(r["storm"], date(r["observed_utc"])): r for r in
                 load_rows(HERE / "data/imd_bulletins_2026.csv")}
    windows = []
    for r in load_rows(HERE / "release/guided_windows.csv.gz"):
        storm, issue = r["storm_id"], date(r["time"])
        valid = issue + timedelta(hours=24)
        official = lead = ""
        if r["split"] == "historical":
            original = history[storm, issue]
            current = float(original["current_wind"])
            if float(original["future_wind"]) != float(r["observed"]):
                raise ValueError(f"Historical outcome mismatch for {storm} at {issue}")
        elif r["split"] == "bulletins":
            original = bulletins[storm, issue]
            current = (float(original["wind_low_kt"]) + float(original["wind_high_kt"])) / 2
            official = original["official_24h_mid_kt"]
            lead = (valid - date(original["published_utc"])).total_seconds() / 3600
        else:
            raise ValueError(f"Unexpected split {r['split']}")
        flag = int(r["guided_budget_flag"])
        label = r["ri"]
        outcome = "ambiguous" if label == "" else {
            (1,1): "hit", (1,0): "miss", (0,1): "false_alarm", (0,0): "correct_negative"
        }[int(label), flag]
        windows.append(dict(split=r["split"], storm=storm, issue_utc=issue.isoformat(),
                            valid_utc=valid.isoformat(), current_kt=current,
                            guidance_sources=r["guidance"], standard_kt=float(r["strict_kt"]),
                            guided_kt=float(r["guided_budget_kt"]), observed_kt=float(r["observed"]),
                            bulletin_official_kt=official, hours_from_bulletin_to_valid=lead,
                            actual_ri=label, higher_detection_flag=flag,
                            lower_alarm_flag=int(r["guided_allocated_flag"]), outcome=outcome))
    return windows


def summarize(rows):
    return dict(windows=len(rows), with_guidance=sum(bool(r["guidance_sources"]) for r in rows),
                hits=sum(r["outcome"]=="hit" for r in rows), misses=sum(r["outcome"]=="miss" for r in rows),
                false_alarms=sum(r["outcome"]=="false_alarm" for r in rows),
                wind_mae_kt=round(mean(abs(r["guided_kt"]-r["observed_kt"]) for r in rows),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    rows = audit()
    folder.mkdir(exist_ok=True, parents=True)
    write_rows(folder/"windows.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"],row["storm"]].append(row)
    storms = [dict(split=s, storm=k, **summarize(v)) for (s,k),v in sorted(groups.items())]
    write_rows(folder/"storms.csv", storms)
    for split in ("historical","bulletins"):
        portion = [r for r in rows if r["split"]==split]
        print(split, summarize(portion))
        for available in (True,False):
            subset = [r for r in portion if bool(r["guidance_sources"])==available]
            if subset:
                print(" Guidance available:", available, summarize(subset))
    matched = [r for r in rows if r["bulletin_official_kt"]!=""]
    for name in ("current_kt","standard_kt","bulletin_official_kt","guided_kt"):
        if matched:
            print("Matched bulletin MAE", len(matched), name,
                  round(mean(abs(float(r[name])-r["observed_kt"]) for r in matched),3))
