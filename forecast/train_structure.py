"""Train on pre-2020 storms. Choose the wind blend and RI cutoff on forward folds."""
import gzip
import json
import warnings
from collections import Counter

import numpy as np

from agency_history import ARCHIVE, inputs, read_history
from observations import timestamp
from precision_model import logistic
from precision_fit import train_trees
from predict import load_model, predict
from structure_ri import PARAMETERS, component_outputs
from track_history import input_data

TARGET_FALSE_RATE = .0157


def risk_fit(x, y, weights, cuts, penalty):
    # Estimate one slope across wind-change thresholds with separate intercepts.
    # Return the intercept and slopes for a 30 kt increase.
    n, p = x.shape
    thresholds = np.array(cuts)
    labels = (y[:, None] >= thresholds).astype(float)
    slopes = np.zeros(p-1)
    offsets = np.log((labels.sum(axis=0)+1)/(n-labels.sum(axis=0)+1))
    xs = x[:, 1:]
    for _ in range(30):
        logits = (xs @ slopes)[:, None]+offsets
        prob = 1/(1+np.exp(-np.clip(logits,-35,35)))
        error = (labels-prob)*weights[:,None]/len(cuts)
        h = prob*(1-prob)*weights[:,None]/len(cuts)
        cov = xs.T @ (h.sum(axis=1)[:,None]*xs) + np.diag(penalty[1:])
        cross = xs.T @ h
        system = np.block([[cov, cross], [cross.T, np.diag(h.sum(axis=0)+1e-7)]])
        grad = np.r_[xs.T @ error.sum(axis=1)-penalty[1:]*slopes, error.sum(axis=0)]
        delta = np.linalg.solve(system,grad)
        slopes += delta[:p-1]
        offsets += delta[p-1:]
        if np.max(np.abs(delta)) < 1e-6:
            break
    return np.r_[offsets[cuts.index(30)],slopes].tolist()


def fit(examples):
    rows = [e for e in examples if e[1] is not None]
    raw = np.array([e[1] for e in rows],dtype=float)
    years = np.array([int(e[0]["SEASON"]) for e in rows])
    target = np.array([float(e[0]["future_wind"])-float(e[0]["current_wind"]) for e in rows])
    sizes = Counter(e[0]["storm_id"] for e in rows)
    weight = np.array([sizes[e[0]["storm_id"]]**(-.25) for e in rows])*2.**((years-max(years))/16)
    weight /= weight.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(raw,axis=0))
    missing = np.isnan(raw)
    aligned = np.where(missing,median,raw)
    scale = np.maximum(aligned.std(axis=0),.08)
    z = np.clip((aligned-median)/scale,-4,4)
    flags = np.where((missing.mean(axis=0)>.02)&(missing.mean(axis=0)<.98))[0]
    rng = np.random.default_rng(434)
    # Include intensifying analogues in the basis even though RI is infrequent.
    centers = np.vstack([z[rng.choice(np.where(mask)[0],min(count,sum(mask)),replace=False)]
                            for mask,count in [(target<10,80),((target>=10)&(target<30),42),(target>=30,30)]])
    radial = np.column_stack([np.exp(-np.mean((z-c)**2,axis=1)/.65) for c in centers])
    x = np.column_stack([np.ones(len(z)),z,missing[:,flags],radial])
    penalty = np.r_[1e-6,np.full(x.shape[1]-1,6.)]
    beta = np.zeros(x.shape[1])
    for _ in range(20):
        robust = weight*6/np.maximum(6,abs(target-x@beta))
        beta = np.linalg.solve(x.T@(robust[:,None]*x)+np.diag(penalty),x.T@(robust*target))
    return dict(median=median.tolist(),scale=scale.tolist(),flags=flags.tolist(),centers=centers.tolist(),
                wind=beta.tolist(),ordinal=risk_fit(x,target,weight,[10,20,30,40],penalty),
                direct=risk_fit(x,target,weight,[30],penalty),
                risk_tree=train_trees(aligned,(target>=30).astype(float),weight,True,3,160))


def examples(splits, need_base=True):
    model = load_model("track")
    with gzip.open(ARCHIVE,"rt") as f:
        agency = read_history(f)
    rows = input_data(splits)
    return [(r, inputs(r,agency.get(r["storm_id"],{}),timestamp(r["time"]),model["precision"]["motion"]),
             predict(model,r) if need_base else None) for r in rows]


def calibrate(folds):
    # The base app is frozen. All new candidate predictions in this table
    # were made with parameters fitted on strictly earlier storm seasons.
    records = []
    for examples_, model in folds:
        for r, x, base in examples_:
            delta, signals = component_outputs(x,model) if x is not None else (0,[0]*4)
            w = float(r["current_wind"])
            records.append((int(r["ri"]),float(r["future_wind"]),int(r["SEASON"]),
                            x is not None,base[0],max(0,min(200,w+delta)),base[2],
                            [*signals,base[1],logistic((base[0]-w-27)/7)]))
    truth,actual,years,eligible,wind,newwind,baseflag,signals = map(np.array,zip(*records))
    truth = truth.astype(bool)
    budget = int((~truth).sum()*TARGET_FALSE_RATE)
    spent = int(np.sum(~eligible&baseflag&~truth))
    shares = [0.,.25,.5,.75,1.]
    share = min(shares,key=lambda a: np.mean(abs(wind+a*eligible*(newwind-wind)-actual)))
    weights = [np.eye(6)[i] for i in range(6)]
    weights.extend([np.array(w)/sum(w) for w in [(2,1,1,0,0,0),(1,1,1,1,1,1),(1,0,1,0,0,1),
                     (0,1,1,0,0,1),(1,1,1,0,0,2),(1,1,0,0,1,0),(1,0,1,0,1,1),(0,0,1,0,1,1),
                     (0,0,1,2,0,1),(1,0,0,2,1,0),(0,0,0,1,1,1)]])
    best = {}
    if spent > budget:
        raise ValueError("The fallback alone exceeds the development budget")
    for mix in weights:
        score = signals @ mix
        neg = np.sort(score[eligible&~truth])[::-1]
        order = np.argsort(-score[eligible],kind="stable")
        y = truth[eligible][order]
        ap = np.mean((np.cumsum(y)/np.arange(1,len(y)+1))[y])
        for allowed in range(min(8*budget+1,len(neg))):
            cut = float(np.nextafter(neg[allowed],np.inf))
            flag = np.where(eligible,score>=cut,baseflag)
            hits, false = int(sum(flag&truth)),int(sum(flag&~truth))
            first = years<=2017
            stability = min(sum(flag&truth&first),sum(flag&truth&~first))
            tie = (stability,float(ap),-false)
            ranks = {"joint":(min(hits/(.5*sum(truth)),(budget+1)/(false+1)),hits,*tie)}
            if false<=budget:
                ranks["budget"] = (hits,*tie)
            if hits>=.5*sum(truth):
                ranks["detection"] = (-false,hits,*tie)
            for name, rank in ranks.items():
                if name not in best or rank > best[name][0]:
                    best[name] = rank,dict(risk_weights=mix.tolist(),cut=cut,
                                          forward_tp=hits,forward_fp=false)
    return dict(**best["joint"][1],wind_share=share,
                alternatives={k:v[1] for k,v in best.items() if k!="joint"},
                forward_budget=budget,forward_windows=len(truth),forward_eligible=int(sum(eligible)))


def train():
    early = examples({"train"}, need_base=False)
    dev = examples({"development"})
    first = [e for e in dev if int(e[0]["SEASON"])<=2017]
    second = [e for e in dev if int(e[0]["SEASON"])>=2018]
    groups = [{e[0]["storm_id"] for e in group} for group in (early,first,second)]
    if any(a&b for i,a in enumerate(groups) for b in groups[:i]):
        raise ValueError("A storm crosses fitting and forward validation periods")
    policy = calibrate([(first,fit(early)),(second,fit(early+first))])
    final = fit(early+dev)
    final.update(policy)
    final["training_end_season"] = 2019
    final["training_storms"] = len(groups[0]|groups[1]|groups[2])
    data = (json.dumps(final,separators=(",",":"),allow_nan=False)+"\n").encode()
    PARAMETERS.write_bytes(gzip.compress(data,mtime=0))
    print(json.dumps(policy), flush=True)


if __name__ == "__main__":
    train()
