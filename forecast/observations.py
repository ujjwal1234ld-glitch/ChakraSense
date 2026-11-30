"""Turn one storm's UTC observations into a 24-hour research forecast."""
import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone

from predict import HERE, load_model, predict
from history_features import OPTIONAL, history_fields
from precision_model import threshold

FIELDS = ("time","current_wind","lat","lon","land_km","current_pressure")
LIMITS = {"current_wind":(0,200),"lat":(-2,38),"lon":(38,108),
          "land_km":(0,20000),"current_pressure":(850,1050),**OPTIONAL}


def timestamp(raw):
    dt = datetime.fromisoformat(raw.replace("Z","+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Include a UTC offset in each timestamp, such as +00:00.")
    return dt.astimezone(timezone.utc)


def latest(stream):
    rows=csv.DictReader(stream)
    if not rows.fieldnames or len(set(rows.fieldnames))!=len(rows.fieldnames) or not set(FIELDS[:-1])<=set(rows.fieldnames):
        raise ValueError("Use the column names shown in the example.")
    history={}
    ids=set()
    for line,row in enumerate(rows,2):
        try:
            if None in row: raise ValueError("Too many columns.")
            t=timestamp(row["time"] or "")
            if t in history: raise ValueError("Duplicate timestamp.")
            ids.add((row.get("storm_id") or "").strip())
            if len(ids)>1: raise ValueError("Supply observations for one storm at a time.")
            values={}
            for name,(lo,hi) in LIMITS.items():
                raw=row.get(name)
                if (name=="current_pressure" or name in OPTIONAL) and not (raw or "").strip():
                    values[name]=None
                    continue
                value=float(raw or "")
                if not math.isfinite(value) or not lo<=value<=hi:
                    raise ValueError(f"{name} must be between {lo} and {hi}.")
                values[name]=value
            history[t]=values
        except ValueError as e:
            raise ValueError(f"Row {line}: {e}") from e
    if not history: raise ValueError("Enter at least one observation.")
    t=max(history)
    row=history[t].copy()
    wind=row["current_wind"]
    def change(name,h):
        before=history.get(t-timedelta(hours=h),{}).get(name)
        return None if before is None or row[name] is None else row[name]-before
    for h in (6,12,24):
        row[f"change_{h}"]=change("current_wind",h)
    for target,source in [("latitude_change_6","lat"),("longitude_change_6","lon"),("land_change_6","land_km")]:
        row[target]=change(source,6)
    row["pressure_change_12"]=change("current_pressure",12)
    row["hours_since_first"]=(t-min(history)).total_seconds()/3600
    row["recent_peak_loss"]=max(o["current_wind"] for dt,o in history.items() if t-dt<=timedelta(hours=24))-wind
    angle=2*math.pi*t.timetuple().tm_yday/365.25
    row["season_sin"],row["season_cos"]=math.sin(angle),math.cos(angle)
    coast=math.exp(-row["land_km"]/120)
    row["coastal_wind"]=wind*coast
    d=row["land_change_6"]
    row["approach_wind"]=None if d is None else wind*math.exp(-max(0,row["land_km"]+2*d)/120)
    row["ocean_trend"]=None if row["change_12"] is None else row["change_12"]*(1-coast)
    row["strong_wind"]=max(0,wind-55)
    row.update(history_fields(history,t))
    # Match the nine-significant-digit track CSV used during fitting.
    return t,{k:None if v is None else float(f"{v:.9g}") for k,v in row.items()}


def forecast(stream):
    t,row=latest(stream)
    model=load_model("track")
    w,p,flag=predict(model,row)
    return dict(issue_utc=t.isoformat(),valid_utc=(t+timedelta(hours=24)).isoformat(),
                current_wind_kt=row["current_wind"],forecast_wind_kt=round(w,2),
                ri_score=round(p,6),ri_threshold=threshold(row,model["precision"]),ri_flag=flag)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=argparse.FileType("r",encoding="utf-8-sig"))
    print(json.dumps(forecast(parser.parse_args().input),indent=2))
