"""Record a forecast before the outcome and later match the exact verification time.

Use: python forecast/shadow.py --help. Local records are append-only through this CLI.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import sqlite3
from datetime import datetime,timezone,timedelta
from pathlib import Path

from observations import latest,timestamp
from predict import HERE,load_model,predict


def utc(dt):
    return dt.astimezone(timezone.utc).isoformat()


def identity():
    files=("predict.py","coastal.py","precision_model.py","history_features.py","observations.py",
           "joint_ri.py","data/coast_grid.json","release/track.json","release/coastal_track.json",
           "release/precision_track.json.gz","release/joint_candidate.json.gz")
    digest=hashlib.sha256()
    for name in files:
        digest.update(name.encode()+b"\0"+hashlib.sha256((HERE/name).read_bytes()).digest())
    return digest.hexdigest()


def connect(path):
    db=sqlite3.connect(path)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
      CREATE TABLE IF NOT EXISTS forecasts(
        storm TEXT, observed TEXT, valid TEXT NOT NULL, recorded TEXT NOT NULL,
        released TEXT NOT NULL, source TEXT NOT NULL, input_hash TEXT NOT NULL, model_hash TEXT NOT NULL,
        now_wind REAL NOT NULL, wind REAL NOT NULL, strict_score REAL NOT NULL, strict_flag INTEGER NOT NULL,
        balanced_score REAL NOT NULL, balanced_flag INTEGER NOT NULL, PRIMARY KEY(storm,observed));
      CREATE TABLE IF NOT EXISTS outcomes(
        storm TEXT, observed TEXT, actual REAL NOT NULL, source TEXT NOT NULL, recorded TEXT NOT NULL,
        PRIMARY KEY(storm,observed), FOREIGN KEY(storm,observed) REFERENCES forecasts(storm,observed));
      CREATE TABLE IF NOT EXISTS inputs(input_hash TEXT PRIMARY KEY, observations_csv TEXT NOT NULL);
    """)
    return db


def record(db,path,released,source,clock):
    from joint_ri import alert,components,load_candidate
    text=path.read_text(encoding="utf-8-sig")
    rows=list(csv.DictReader(io.StringIO(text)))
    ids={(r.get("storm_id") or "").strip() for r in rows}
    if len(ids)!=1 or not all(ids):
        raise ValueError("Include one nonempty storm_id on every input row.")
    storm=ids.pop()
    observed,row=latest(io.StringIO(text))
    valid=observed+timedelta(hours=24)
    if not observed<=released<=clock<valid:
        raise ValueError("Require observation time <= bulletin release <= current UTC, before verification time.")
    if not source.strip():raise ValueError("Provide the source of the issue-time observations.")
    model=load_model("track")
    wind,score,flag=predict(model,row)
    candidate=load_candidate()
    prior={k:v for k,v in model.items() if k!="precision"}
    signals,_=components(row,model,prior,candidate)
    experimental,expflag=alert(signals,candidate)
    values=(storm,utc(observed),utc(valid),utc(clock),utc(released),source,
            hashlib.sha256(text.encode()).hexdigest(),identity(),row["current_wind"],wind,score,
            int(flag),experimental,int(expflag))
    with db:
        db.execute("INSERT OR IGNORE INTO inputs VALUES (?,?)",(values[6],text))
        db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",values)
    return dict(storm=storm,recorded_utc=utc(clock),valid_utc=utc(valid),forecast_wind_kt=round(wind,2),
                strict_flag=flag,experimental_balanced_flag=expflag)


def verify(db,storm,valid,wind,source,clock):
    if clock<valid or not math.isfinite(wind) or not 0<=wind<=200 or not source.strip():
        raise ValueError("Use a past verification time, observed wind in [0,200] kt and its source.")
    observed=utc(valid-timedelta(hours=24))
    with db:
        if not db.execute("SELECT 1 FROM forecasts WHERE storm=? AND observed=? AND valid=?",
                          (storm,observed,utc(valid))).fetchone():
            raise ValueError("No recorded forecast for this storm and exact verification time.")
        db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?)",(storm,observed,wind,source,utc(clock)))


def report(db):
    # Retain pending rows and report by model fingerprint to avoid mixing releases.
    result={}
    for r in db.execute("SELECT f.*, o.actual FROM forecasts f LEFT JOIN outcomes o USING(storm,observed)"):
        group=result.setdefault(r["model_hash"],dict(logged=0,verified=0,pending=0,errors=[],
            strict=dict(tp=0,fp=0,fn=0,tn=0),balanced=dict(tp=0,fp=0,fn=0,tn=0)))
        group["logged"]+=1
        if r["actual"] is None:
            group["pending"]+=1
            continue
        group["verified"]+=1
        group["errors"].append(abs(r["wind"]-r["actual"]))
        truth=r["actual"]-r["now_wind"]>=30
        for name in ("strict","balanced"):
            flag=bool(r[name+"_flag"])
            group[name][("tp" if flag else "fn") if truth else ("fp" if flag else "tn")]+=1
    for g in result.values():
        errors=g.pop("errors")
        g["wind_mae_kt"]=sum(errors)/len(errors) if errors else None
        g["within_10kt"]=sum(e<=10 for e in errors)/len(errors) if errors else None
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=Path("shadow.sqlite"))
    sub=parser.add_subparsers(dest="action",required=True)
    log=sub.add_parser("record",help="Record current inputs before the 24-hour outcome.")
    log.add_argument("csv",type=Path)
    log.add_argument("--released",type=timestamp,required=True,help="Latest input's actual publication time, with UTC offset.")
    log.add_argument("--source",required=True,help="Bulletin URL or identifier.")
    obs=sub.add_parser("verify",help="Record a later observed wind for an existing forecast.")
    obs.add_argument("storm")
    obs.add_argument("valid",type=timestamp)
    obs.add_argument("wind",type=float)
    obs.add_argument("--source",required=True)
    sub.add_parser("report")
    args=parser.parse_args()
    now=datetime.now(timezone.utc)
    db=connect(args.db)
    try:
        if args.action=="record":output=record(db,args.csv,args.released,args.source,now)
        elif args.action=="verify":
            verify(db,args.storm,args.valid,args.wind,args.source,now)
            output=report(db)
        else:output=report(db)
        print(json.dumps(output,indent=2))
    except sqlite3.IntegrityError:
        parser.exit(2,"A forecast or observation already exists for this storm and time.\n")
    except (OSError,ValueError) as error:
        parser.exit(2,str(error)+"\n")
    finally:db.close()
