"""Fit and freeze the coastal models. The test rows never enter fit or selection."""
import csv
import json
from pathlib import Path

import numpy as np

from coastal import HERE, predictors

def matrix(rows, mode, params=None):
    raw = np.array([predictors(r,mode) for r in rows])
    if params is None:
        mean,scale = raw.mean(axis=0), raw.std(axis=0).clip(.01)
        z = np.clip((raw-mean)/scale,-5,5)
        rng = np.random.default_rng(1409)
        centers=z[rng.choice(len(z),min(72,len(z)),replace=False)]
        params=dict(mode=mode,mean=mean.tolist(),scale=scale.tolist(),centers=centers.tolist())
    else:
        z=np.clip((raw-params["mean"])/params["scale"],-5,5)
        centers=np.array(params["centers"])
    radial=np.column_stack([np.exp(-np.mean((z-c)**2,axis=1)) for c in centers])
    return np.column_stack([np.ones(len(z)),z,radial]),params


def weighted_ridge(x,y,weight,penalty):
    gram=x.T@(x*weight[:,None])+penalty
    return np.linalg.solve(gram,x.T@(weight*y))


def fit(rows,mode):
    x,params=matrix(rows,mode)
    current=np.array([float(r["current_wind"]) for r in rows])
    future=np.array([float(r["future_wind"]) for r in rows])
    # Higher penalties on collinear inputs stabilize fits on small storm samples.
    regularizer=np.eye(x.shape[1]);regularizer[0,0]=1e-6
    weight=np.ones(len(x))
    if mode=="track":
        years=np.array([int(r["SEASON"]) for r in rows])
        weight=2.**((years-years.max())/22.)
    delta=future-current
    beta=weighted_ridge(x,delta,weight,12*regularizer)
    for _ in range(12):
        robust=weight*6/np.maximum(6,abs(delta-x@beta))
        beta=weighted_ridge(x,delta,robust,12*regularizer)
    params["wind"]=beta.tolist()

    # Share slopes across ordered wind-change thresholds. Moderate intensification
    # supplies more training examples than fitting the rare >=30 kt class alone.
    label_wind=np.array([float(r.get("label_wind",r["current_wind"])) for r in rows])
    changes=future-label_wind
    cuts=(10,20,30)
    expanded=np.tile(x,(len(cuts),1))
    shifts=np.repeat(np.eye(len(cuts))[:,:-1],len(rows),axis=0)
    design=np.column_stack([expanded,shifts])
    outcome=np.concatenate([changes>=cut for cut in cuts]).astype(float)
    weights=np.tile(weight,len(cuts))
    penalty=6*np.eye(design.shape[1])
    penalty[0,0]=1e-5
    penalty[-2:,-2:]=np.eye(2)*1e-5
    beta=np.zeros(design.shape[1])
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(design@beta,-35,35)))
        curvature=weights*p*(1-p)
        grad=design.T@(weights*(outcome-p))-penalty@beta
        step=np.linalg.solve(design.T@(curvature[:,None]*design)+penalty,grad)
        beta+=step
        if np.max(abs(step))<1e-7:
            break
    params["risk"]=beta[:x.shape[1]].tolist()
    return params


def candidate(rows,model):
    x,_=matrix(rows,model["mode"],model)
    now=np.array([float(r["current_wind"]) for r in rows])
    return (np.clip(now+x@model["wind"],0,200),
            1/(1+np.exp(-np.clip(x@model["risk"],-40,40))))


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["storm_id"],r["time"]


def train(mode):
    prefix="track_" if mode=="track" else ""
    all_rows=read(HERE/"data"/(prefix+"samples.csv"))
    splits={}
    for r in all_rows:
        sid=r["storm_id"]
        if splits.setdefault(sid,r["split"])!=r["split"]:
            raise ValueError("Storm shared between periods")
    if len(set(map(key,all_rows)))!=len(all_rows):
        raise ValueError("Duplicate issue time within storm")
    train=[r for r in all_rows if r["split"]=="train"]
    frozen=fit(train,mode)
    if mode=="track":
        val=[r for r in all_rows if r["split"]=="development"]
        wind,risk=candidate(val,frozen)
    else:
        val=train
        wind,risk=np.empty(len(val)),np.empty(len(val))
        folds=np.array([int(r["fold"]) for r in train])
        if len(set((r["storm_id"],r["fold"]) for r in train))!=len(set(r["storm_id"] for r in train)):
            raise ValueError("A storm crosses satellite folds")
        for fold in np.unique(folds):
            held=folds==fold
            sub=fit([r for r,flag in zip(val,held) if not flag],mode)
            wind[held],risk[held]=candidate([r for r,flag in zip(val,held) if flag],sub)

    baseline={key(r):r for r in read(HERE/"release"/(prefix+"predictions.csv"))
              if r["split"]==val[0]["split"]}
    old_wind=np.array([float(baseline[key(r)]["forecast_wind_kt"]) for r in val])
    old_risk=np.array([float(baseline[key(r)]["ri_score"]) for r in val])
    actual=np.array([float(r["future_wind"]) for r in val])
    ri=np.array([int(r["ri"])==1 for r in val])
    shares=(0,.25,.5,.75,1.)
    best_wind=min(shares,key=lambda a:abs(old_wind+a*(wind-old_wind)-actual).mean())
    # Maximize F1.5, valuing missed events while capping validation false alarms
    # at 10% of non-events. Ties prefer fewer false alarms and higher thresholds.
    candidates=[]
    for a in shares:
        scores=old_risk+a*(risk-old_risk)
        for cut in np.arange(5,61)/100:
            flag=scores>=cut
            tp,fp=np.sum(flag&ri),np.sum(flag&~ri)
            if fp<=.1*sum(~ri):
                f=3.25*tp/(2.25*sum(ri)+tp+fp)
                candidates.append((f,-fp,cut,-a))
    _,_,cut,neg_share=max(candidates)
    frozen.update(wind_share=best_wind,risk_share=-neg_share,threshold=float(cut))
    dest=HERE/"release"/("coastal_"+mode+".json")
    dest.write_text(json.dumps(frozen,separators=(",",":"),allow_nan=False)+"\n")
    print(mode, "selection windows",len(val),"wind share",best_wind,"risk share",-neg_share,"RI threshold",cut)

if __name__=="__main__":
    for mode in ("track","satellite"):
        train(mode)
