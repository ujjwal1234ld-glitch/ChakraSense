"""Freeze wind blends and RI cutoffs using storms through 2019."""
import hashlib
import gzip
import json

import numpy as np

from coastal import HERE
from history_features import ADDITIONAL_STRUCTURE_FIELDS,AGENCY_HISTORY,OPTIONAL,features,motion_inputs
from precision_fit import train_trees
from precision_model import candidates,profile
from predict import load_model,predict
from track_history import input_data
from train_coastal import weighted_ridge

# 1.5% of non-RI development windows corresponds to roughly 12 false flags
# per 800 non-events. An independent period may have a different count.
MAX_FPR=.015


def without_agencies(r):
    return {**r,**dict.fromkeys((*OPTIONAL,*AGENCY_HISTORY))}


def motion_fit(rows):
    x=np.array([motion_inputs(r) for r in rows])
    y=np.array([r["_motion_target"] for r in rows])
    return np.linalg.solve(x.T@x+15*np.eye(x.shape[1]),x.T@y).T.tolist()


def regression(x,y,ri,weights):
    mean,scale=x.mean(axis=0),x.std(axis=0).clip(.02)
    z=np.clip((x-mean)/scale,-5,5)
    rng=np.random.default_rng(209)
    centers=z[rng.choice(len(z),112,replace=False)]
    radial=np.column_stack([np.exp(-np.mean((z-c)**2,axis=1)/.55) for c in centers])
    b=np.column_stack((np.ones(len(x)),z,radial))
    penalty=np.eye(b.shape[1])
    penalty[0,0]=1e-6
    wind=weighted_ridge(b,y,weights,10*penalty)
    for _ in range(14):
        robust=weights*5/np.maximum(5,abs(y-b@wind))
        wind=weighted_ridge(b,y,robust,10*penalty)
    # Pool learning across moderate and rapid intensification, as in the coastal fit.
    cuts=(10,20,30)
    design=np.column_stack((np.tile(b,(3,1)),np.repeat(np.eye(3)[:,:2],len(x),axis=0)))
    outcomes=np.concatenate([y>=c for c in cuts])
    if not np.array_equal(ri,y>=30):raise ValueError("Inconsistent RI targets")
    weight=np.tile(weights,3)
    reg=7*np.eye(design.shape[1])
    reg[0,0]=1e-6
    reg[-2:,-2:]=np.eye(2)*1e-6
    coef=np.zeros(design.shape[1])
    for _ in range(40):
        prob=1/(1+np.exp(-np.clip(design@coef,-40,40)))
        h=weight*prob*(1-prob)
        step=np.linalg.solve(design.T@(h[:,None]*design)+reg,design.T@(weight*(outcomes-prob))-reg@coef)
        coef+=step
        if max(abs(step))<1e-7:break
    return dict(mean=mean.tolist(),scale=scale.tolist(),centers=centers.tolist(),
                wind=wind.tolist(),ri=coef[:b.shape[1]].tolist())


def fit(rows):
    full=motion_fit(rows)
    # Out-of-fold motion estimates keep each training storm's future coordinates
    # out of its own wind-model inputs.
    folds=np.array([int(hashlib.sha256(r["storm_id"].encode()).hexdigest()[:8],16)%5 for r in rows])
    models=[motion_fit([r for i,r in enumerate(rows) if folds[i]!=f]) for f in range(5)]
    inputs=[]
    selection=[]
    for i,r in enumerate(rows):
        inputs.append(features(r,models[folds[i]]))
        selection.append(i)
        if i%3==0:
            inputs.append(features(without_agencies(r),models[folds[i]]))
            selection.append(i)
    x=np.array(inputs)
    delta=np.array([float(r["future_wind"])-float(r["current_wind"]) for r in rows])[selection]
    ri=np.array([int(r["ri"]) for r in rows])[selection]
    years=np.array([int(r["SEASON"]) for r in rows])[selection]
    weight=2.**((years-2015)/16)
    reg=regression(x,delta,ri,weight)
    simple=regression(x[:,:-ADDITIONAL_STRUCTURE_FIELDS],delta,ri,weight)
    return dict(motion=full,regression=reg,simple=simple,
                wind_tree=train_trees(x,delta,weight,False,3,140),
                risk_tree=train_trees(x,ri,weight,True,2,110))


def policy(winds,risks,actual,ri,budget):
    # Small, fixed blend grid. Select wind by MAE. Select the RI mixture by
    # hits at the budget, then average precision; ties prefer the old scores.
    blends=[np.array([i,j,4-i-j,0])/4 for i in range(4,-1,-1) for j in range(4-i,-1,-1)]
    blends.extend(np.array(b) for b in [(0,0,0,1),(.5,0,0,.5),(0,.5,0,.5),
                                        (0,0,.5,.5),(.25,.25,0,.5),(.25,.25,.25,.25)])
    w=min(blends,key=lambda b:np.mean(abs(winds@b-actual)))
    best=None
    for b in blends:
        p=risks@b
        negatives=np.sort(p[~ri])[::-1]
        allowed=min(budget,len(negatives)-1)
        # Strictly above the first excluded negative score, including ties.
        cut=float(np.nextafter(negatives[allowed],np.inf))
        flag=p>=cut
        hits=int(sum(ri&flag))
        order=np.argsort(-p,kind="stable")
        rank_precision=np.cumsum(ri[order])/np.arange(1,len(p)+1)
        ap=float(np.mean(rank_precision[ri[order]]))
        criterion=(hits,ap)
        if best is None or criterion>best[0]:
            best=(criterion,b,cut,int(sum(~ri&flag)))
    return dict(wind_weights=w.tolist(),risk_weights=best[1].tolist(),threshold=best[2],
                development_tp=best[0][0],development_fp=best[3],
                development_mae=float(np.mean(abs(winds@w-actual))))


def run():
    train=input_data({"train"},motion_targets=True)
    dev=input_data({"development"})
    if {r["storm_id"] for r in train}&{r["storm_id"] for r in dev}:raise ValueError("Storm overlap")
    bundle=fit(train)
    old=load_model("track",archived=True)
    old_preds=[predict(old,r) for r in dev]
    y=np.array([float(r["future_wind"]) for r in dev])
    ri=np.array([int(r["ri"]) for r in dev],dtype=bool)
    policies={}
    budget=int(MAX_FPR*sum(~ri))
    agency=np.array([profile(r)=="agency" for r in dev])
    for name,rows in [("summary",dev),("history",[without_agencies(r) for r in dev]),("agency",dev)]:
        if name=="summary":
            ww,pp,_=np.array(old_preds).T
            winds=np.column_stack([ww]*4)
            risks=np.column_stack([pp]*4)
        else:
            output=[candidates(r,bundle,prev) for r,prev in zip(rows,old_preds)]
            winds,risks=map(np.array,zip(*output))
        if name=="agency":
            policies[name]=policy(winds[agency],risks[agency],y[agency],ri[agency],budget)
        else:
            policies[name]=policy(winds,risks,y,ri,budget)
        if name=="history":
            cfg=policies[name]
            flags=risks@cfg["risk_weights"]>=cfg["threshold"]
            budget-=int(sum(flags&~agency&~ri))
    bundle["policies"]=policies
    data=(json.dumps(bundle,separators=(",",":"),allow_nan=False)+"\n").encode()
    (HERE/"release/precision_track.json.gz").write_bytes(gzip.compress(data,mtime=0))
    print(json.dumps(policies,indent=2))


if __name__=="__main__":run()
