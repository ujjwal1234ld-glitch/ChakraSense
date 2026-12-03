"""Read dated US-agency storm structure from the IBTrACS North Indian Ocean archive."""
import argparse
import csv
import gzip
import io
import math
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from coastal import HERE, coast_distance
from history_features import get, motion_inputs
from observations import timestamp

ARCHIVE = HERE / "data/agency_structure.csv.gz"
RANGES = {"wind": (1, 200), "pressure": (850, 1050), "rmw": (1, 300),
          "roci": (1, 800), "poci": (950, 1050), "eye": (1, 150),
          "r34": (1, 600), "r50": (1, 400), "asym34": (0, 600)}
SOURCE = {"wind": "USA_WIND", "pressure": "USA_PRES", "rmw": "USA_RMW",
          "roci": "USA_ROCI", "poci": "USA_POCI", "eye": "USA_EYE"}


def bounded(raw, low, high):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if low <= v <= high else None


def extract(source):
    with (HERE / "data/track_samples.csv").open() as stream:
        storms = {r["storm_id"] for r in csv.DictReader(stream)}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["storm_id", "time", *RANGES], lineterminator="\n")
    writer.writeheader()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            flag = r["IFLAG"].strip()[:1]
            if (r["SID"] not in storms or r["TRACK_TYPE"].strip() != "main"
                    or r["BASIN"].strip() != "NI" or flag not in ("O", "V")):
                continue
            values = {}
            for key, column in SOURCE.items():
                if flag == "O" or key in ("wind", "pressure"):
                    values[key] = bounded(r[column], *RANGES[key])
            if flag == "O":
                for speed in ("34", "50"):
                    radii = [bounded(r["USA_R" + speed + "_" + q], 0, 600)
                             for q in ("NE", "SE", "SW", "NW")]
                    if None not in radii and max(radii) > 0:
                        values["r" + speed] = sum(radii) / 4
                        if speed == "34":
                            values["asym34"] = max(radii) - min(radii)
            if values.get("wind") is not None:
                writer.writerow(dict(storm_id=r["SID"], time=r["ISO_TIME"] + "+00:00", **values))
    ARCHIVE.write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))


def read_history(stream):
    result = defaultdict(dict)
    reader = csv.DictReader(stream)
    if not {"time", "storm_id", "wind"} <= set(reader.fieldnames or ()):
        raise ValueError("Agency observations need storm_id, time and wind columns.")
    for row in reader:
        obs = {}
        for key, limits in RANGES.items():
            value = (row.get(key) or "").strip()
            if value:
                obs[key] = bounded(value, *limits)
                if obs[key] is None:
                    raise ValueError("Invalid agency value for " + key)
        time = timestamp(row["time"])
        sid = row["storm_id"].strip()
        if not sid or time in result[sid] or "wind" not in obs:
            raise ValueError("Require a storm ID, unique agency time and valid wind.")
        result[sid][time] = obs
    return result


def inputs(row, history, issue, motion):
    # Failed or stale joins must use the previously released forecast.
    recent = sorted(((issue - time).total_seconds() / 3600, obs)
                    for time, obs in history.items() if issue - timedelta(hours=36) <= time <= issue)
    if not recent or recent[0][0] > 6:
        return None
    def near(key, lag, tolerance):
        options = [(abs(age-lag), age, obs[key]) for age, obs in recent
                   if key in obs and abs(age-lag) <= tolerance]
        return min(options)[2] if options else None

    current = get(row, "current_wind")
    wind = near("wind", 0, 6)
    pressure = near("pressure", 0, 6)
    rmw = near("rmw", 0, 6)
    r34 = near("r34", 0, 6)
    roci = near("roci", 0, 6)
    poci = near("poci", 0, 6)
    land = get(row, "land_km")
    lat, lon = get(row, "lat"), get(row, "lon")
    x = motion_inputs(row)
    dy, dx = (sum(a*b for a, b in zip(x, coef)) for coef in motion)
    initial = coast_distance(lat, lon)
    shore = min(land + coast_distance(lat+f*dy, lon+f*dx) - initial for f in (.5, 1))
    wet = 1 - math.exp(-max(0, shore)/130)
    gap = .9*wind - current
    trend = get(row, "change_12")
    # Keep feature ordering identical for fitting and inference. Missing features
    # are represented by None and median-imputed from each fitting period.
    vals = [current, wind, gap, recent[0][0], pressure, rmw, r34, roci, poci,
            near("eye", 0, 6), near("r50", 0, 6), near("asym34", 0, 6),
            None if not (pressure and poci) else poci-pressure,
            None if not (rmw and r34) else rmw/r34,
            None if not (rmw and roci) else rmw/roci,
            None if not rmw else wind/rmw, lat, lon, math.log1p(land), shore,
            wet, gap*wet, trend*wet, get(row, "season_sin"), get(row, "season_cos"),
            get(row, "change_6"), trend, get(row, "change_24"),
            get(row, "pressure_change_12", None), get(row, "current_pressure", None),
            get(row, "imd_ci", None), get(row, "imd_dp", None), get(row, "since_change"),
            get(row, "recent_peak_loss"), dy, dx, get(row, "wind_delta_3", None)]
    for field, current_value in (("wind", wind), ("pressure", pressure),
                                 ("rmw", rmw), ("r34", r34), ("roci", roci)):
        for h in (6, 12, 24):
            old = near(field, h, 2.99)
            vals.append(None if old is None or current_value is None else current_value-old)
    return vals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ibtracs", type=Path)
    extract(p.parse_args().ibtracs)
