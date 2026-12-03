"""Join a benchmark window only to measurements dated at or before issue time."""
import csv
import gzip
from collections import defaultdict
from datetime import datetime,timedelta

from coastal import HERE
from history_features import history_fields


def input_data(splits, *, motion_targets=False):
    with (HERE/"data/track_samples.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["split"] in splits]
    ids={r["storm_id"] for r in rows}
    histories=defaultdict(dict)
    with gzip.open(HERE/"data/track_history.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            sid=r.pop("storm_id")
            if sid not in ids: continue
            time=datetime.fromisoformat(r.pop("time"))
            if time in histories[sid]: raise ValueError(f"Repeated {sid} at {time}")
            histories[sid][time]={k:float(v) if v else None for k,v in r.items()}
    for row in rows:
        history=histories[row["storm_id"]]
        t=datetime.fromisoformat(row["time"])
        if history[t]["current_wind"]!=float(row["current_wind"]):
            raise ValueError("Track and historical observations disagree")
        extra=history_fields(history,t)
        row.update({k:None if v is None else float(f"{v:.9g}") for k,v in extra.items()})
        if motion_targets:
            if row["split"]!="train": raise ValueError("Future positions are training targets only")
            future=history[t+timedelta(hours=24)]
            row["_motion_target"]=[future[k]-history[t][k] for k in ("lat","lon")]
    return rows
