"""Fit guidance corrections on train storms and freeze the policy on 2016-2019."""
import json
from itertools import product
import numpy as np

from guided_forecast import (POLICY, base_forecasts, estimates, features, released_guidance)
from joint_ri import load_candidate
from observations import timestamp
from predict import load_model
from track_history import input_data


def fit(rows, table):
    points = []
    for r in rows:
        data = table.get((r["storm_id"],timestamp(r["time"])),{})
        x = features(r,data)
        if x is not None:
            points.append((x,float(r["future_wind"])-float(r["current_wind"])))
    if len(points)<30:
        raise ValueError("Insufficient prior storms with guidance")
    x, y = map(np.array,zip(*points))
    penalty = 8*np.eye(x.shape[1])
    penalty[0,0] = .001
    beta = np.zeros(x.shape[1])
    for _ in range(25):
        weights = 7/np.maximum(7,abs(y-x@beta))
        beta = np.linalg.solve(x.T@(weights[:,None]*x)+penalty,x.T@(weights*y))
    cuts = [10,20,30,40]
    design = np.column_stack([np.tile(x,(len(cuts),1)),np.repeat(np.eye(4)[:,[0,1,3]],len(x),axis=0)])
    outcomes = np.concatenate([y>=cut for cut in cuts])
    reg = np.eye(design.shape[1])*12
    reg[0,0] = .001
    reg[-3:,-3:] *= .001
    coef = np.zeros(design.shape[1])
    for _ in range(30):
        prob = 1/(1+np.exp(-np.clip(design@coef,-40,40)))
        step = np.linalg.solve(design.T@((prob*(1-prob))[:,None]*design)+reg,
                               design.T@(outcomes-prob)-reg@coef)
        coef += step
        if max(abs(step))<1e-7:
            break
    return dict(wind=beta.tolist(),risk=coef[:x.shape[1]].tolist(),fit_windows=len(y))


def train():
    table = released_guidance()
    train_rows = input_data({"train"})
    dev = input_data({"development"})
    if {r["storm_id"] for r in train_rows}&{r["storm_id"] for r in dev}:
        raise ValueError("Storm overlap in train and development")
    first = [r for r in dev if int(r["SEASON"])<=2017]
    second = [r for r in dev if int(r["SEASON"])>=2018]
    if {r["storm_id"] for r in first}&{r["storm_id"] for r in second}:
        raise ValueError("Development folds share a storm")
    first_fit = fit(train_rows,table)
    second_fit = fit(train_rows+first,table)
    track,joint = load_model("track"),load_candidate()
    score_rows,wind_rows,flags,labels,actual,availability = [],[],[],[],[],[]
    fallback_scores = []
    for r in dev:
        aids = table.get((r["storm_id"],timestamp(r["time"])),{})
        base = base_forecasts(r,track,joint)
        fold_fit = first_fit if int(r["SEASON"])<=2017 else second_fit
        estimate = estimates(r,aids,base,fold_fit)
        ws,rs = estimate or ([base[0]]*3,[0.]*6)
        wind_rows.append(ws)
        score_rows.append(rs)
        flags.append([base[2],base[4]])
        fallback_scores.append([base[1],base[3]])
        labels.append(int(r["ri"]))
        actual.append(float(r["future_wind"]))
        availability.append(bool(aids))
    winds,risks,flags,y,actual,available = map(np.array,(wind_rows,score_rows,flags,labels,actual,availability))
    y = y.astype(bool)
    options = [np.array([a,b,4-a-b])/4 for a in range(4,-1,-1) for b in range(5-a)]
    wind_mix = min(options,key=lambda b:np.mean(abs(winds@b-actual)))
    # Prespecified simple mixtures of a learned and a physical forecast signal
    # with existing RI evidence. Optimize three explicit objectives on development.
    mixes = list(np.eye(6))
    mixes.extend([np.array(m)/sum(m) for m in ([1,1,1,1,1,1],[2,0,1,2,0,0],[1,0,2,2,0,0],
                 [0,1,1,2,0,0],[2,0,1,0,1,0],[0,1,1,0,1,1],[1,1,1,0,0,0],
                 [0,0,1,1,0,0],[1,0,0,1,0,0],[0,0,1,0,1,0],[1,0,2,0,0,1])])
    best = {}
    budget = int(.01575*sum(~y))
    for mix,idx in product(mixes,range(2)):
        score = risks@mix
        cuts = np.r_[1.001,np.unique(score[available]),0.]
        for cut in cuts:
            flagged = np.where(available,score>=cut,flags[:,idx])
            hits = int(sum(flagged&y))
            false = int(sum(flagged&~y))
            targets = {"joint":(min(hits/(.50*sum(y)),(budget+1)/(false+1)),hits,-false)}
            if false<=budget:
                targets["budget"] = (hits,-false)
            if hits>=.5*sum(y):
                targets["detection"] = (-false,hits)
            for name,rank in targets.items():
                if name not in best or rank>best[name][0]:
                    best[name] = rank,dict(wind_weights=wind_mix.tolist(),risk_weights=mix.tolist(),
                                           fallback=("strict","balanced")[idx],cut=float(cut),
                                           development_hits=hits,development_false=false)
    if best.keys() != {"joint","budget","detection"}:
        raise ValueError("A development policy could not be fitted")
    fitted = fit(train_rows+dev,table)
    fitted.update({k:v[1] for k,v in best.items()})
    # Allocate one false-alarm allowance across guided and unguided windows.
    # Keep all windows, including the ones for which archive joins failed.
    def frontier(values,truth,early,mixtures):
        choices = {}
        for mix in mixtures:
            score = values@mix
            for cut in np.r_[1.001,np.unique(score)]:
                flag = score>=cut
                false = int(sum(flag&~truth))
                if false>budget:
                    continue
                hits = int(sum(flag&truth))
                stable = int(min(sum(flag&truth&early),sum(flag&truth&~early)))
                if false not in choices or (hits,stable)>choices[false][:2]:
                    choices[false] = (hits,stable,mix.tolist(),float(cut))
        return choices
    early = np.array([int(r["SEASON"])<=2017 for r in dev])
    with_aid = frontier(risks[available],y[available],early[available],mixes)
    missing = ~available
    without_aid = frontier(np.array(fallback_scores)[missing],y[missing],early[missing],
                           [np.array(m) for m in [(1.,0.),(.5,.5),(0.,1.)]])
    best_pair = max(((a,b) for a in with_aid for b in without_aid if a+b<=budget),
                    key=lambda pair:(with_aid[pair[0]][0]+without_aid[pair[1]][0],
                                     with_aid[pair[0]][1]+without_aid[pair[1]][1],-sum(pair)))
    a,b = best_pair
    h,_,mix,cut = with_aid[a]
    j,_,fallback_mix,fallback_cut = without_aid[b]
    fitted["allocated"] = dict(wind_weights=wind_mix.tolist(),risk_weights=mix,cut=cut,
                               fallback="calibrated",fallback_weights=fallback_mix,fallback_cut=fallback_cut,
                               development_hits=h+j,development_false=a+b)
    fitted.update(development_windows=len(dev),development_with_guidance=int(sum(available)),
                  initial_train_end=2015,final_train_end=2019,development_end=2019)
    POLICY.write_text(json.dumps(fitted,indent=2)+"\n")
    print(json.dumps({k:v[1] for k,v in best.items()},indent=2))


if __name__=="__main__":
    train()
