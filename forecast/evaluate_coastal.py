"""Compare the frozen model, previous release, and persistence on identical windows."""
import csv
import json
import math
from collections import defaultdict
from itertools import groupby

from predict import HERE, load_model, predict


def metrics(records):
    errors=[abs(w-float(r["future_wind"])) for r,w,p,flag in records]
    tp=fp=fn=tn=0
    positive_storms=set()
    detected=set()
    for r,_,_,flag in records:
        truth=int(r["ri"])
        if truth: positive_storms.add(r["storm_id"])
        if flag and truth:
            tp+=1
            detected.add(r["storm_id"])
        elif flag: fp+=1
        elif truth: fn+=1
        else: tn+=1
    # Group tied scores before accumulating precision-recall steps.
    hits=count=0
    ap=0.
    for _,rows in groupby(sorted(records,key=lambda t:-t[2]),key=lambda t:t[2]):
        rows=list(rows)
        positives=sum(int(t[0]["ri"]) for t in rows)
        hits+=positives
        count+=len(rows)
        ap+=positives/ max(1,tp+fn)*hits/count
    return dict(windows=len(records),storms=len(set(t[0]["storm_id"] for t in records)),
                wind_mae=sum(errors)/len(errors),wind_rmse=math.sqrt(sum(e*e for e in errors)/len(errors)),
                within_5kt=sum(e<=5 for e in errors)/len(errors),within_10kt=sum(e<=10 for e in errors)/len(errors),
                tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),average_precision=ap,
                ri_storms=len(positive_storms),ri_storms_detected=len(detected))


def evaluate():
    report={}
    replay={}
    for mode,prefix in [("track","track_"),("satellite","")]:
        model=load_model(mode,candidate=True,archived=True)
        baseline={k:v for k,v in model.items() if k!="coastal"}
        splits=defaultdict(lambda:defaultdict(list))
        replay[mode]=[]
        with (HERE/"data"/(prefix+"samples.csv")).open(newline="") as f:
            for r in csv.DictReader(f):
                split=r["split"]
                if split=="train": continue
                for name,bundle in [("previous",baseline),("coastal",model)]:
                    w,p,flag=predict(bundle,r)
                    splits[split][name].append((r,w,p,flag))
                    deployed = "coastal" if mode == "track" else "previous"
                    if split=="test" and name==deployed:
                        replay[mode].append([r["storm_id"],r["time"][:16].replace("T"," "),
                            float(r["current_wind"]),w,float(r["future_wind"]),int(r["ri"]),p,flag])
                splits[split]["persistence"].append((r,float(r["current_wind"]),0.,False))
        report[mode]={split:{k:metrics(v) for k,v in groups.items()} for split,groups in splits.items()}
    return report,replay


if __name__=="__main__":
    scores,_=evaluate()
    print(json.dumps(scores,indent=2))
