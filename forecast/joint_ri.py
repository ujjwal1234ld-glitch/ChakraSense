"""Compare a storm-balanced RI classifier with the frozen wind and RI models.

Training requires NumPy. Test labels are only read by the evaluate command.
"""
import argparse
import gzip
import json
import math

from coastal import HERE
from evaluate_coastal import metrics
from history_features import features,get
from precision_model import logistic,candidates
from precision_model import profile
from predict import load_model,predict
from track_history import input_data


def indicators(row,motion):
    base=features(row,motion)
    w=get(row,"current_wind")
    diff=get(row,"us_wind",w/0.9)*0.9-w
    du=get(row,"us_delta_12")
    d6,d12=get(row,"change_6"),get(row,"change_12")
    ci=get(row,"ci_delta_12")
    dp=get(row,"us_pressure_delta_12")
    coast=1-math.exp(-get(row,"land_km")/130)
    drift=min(40,max(-30,du-d12))
    extra=[diff,du,ci,dp,d6-d12/2,drift,diff*du/10,diff*d12/10,
           get(row,"since_change",12),max(0,60-w),max(0,w-65),get(row,"recent_peak_loss")]
    return base+extra+[v*coast for v in extra]


def new_risk(row,fit):
    raw=indicators(row,fit["motion"])
    z=[max(-4,min(4,(v-m)/s)) for v,m,s in zip(raw,fit["mean"],fit["scale"])]
    out=[]
    network_input=[1,*z]
    for params in fit["networks"]:
        h=[1]+[math.tanh(sum(a*b for a,b in zip(unit,network_input))) for unit in params["hidden"]]
        out.append(logistic(sum(a*b for a,b in zip(params["output"],h))))
    return sum(out)/len(out)


def components(row,model,prior,fit):
    w,p,_=predict(prior,row)
    winds,risks=candidates(row,model["precision"],(w,p))
    mode=profile(row)
    if mode=="summary":
        raise ValueError("The balanced RI rule needs timestamped history or prepared history features.")
    policy=model["precision"]["policies"][mode]
    wind=sum(a*b for a,b in zip(winds,policy["wind_weights"]))
    change=wind-get(row,"current_wind")
    # A large predicted change is additional evidence for RI in the current
    # window. This transform is a ranking signal, not a calibrated probability.
    signal=logistic((change-27)/7)
    return [sum(a*b for a,b in zip(risks,policy["risk_weights"])),new_risk(row,fit),
            signal,risks[3],p],wind


def fit_networks(rows,seed=3503):
    import numpy as np
    from train_precision import motion_fit,without_agencies
    motion=motion_fit(rows)
    # Learn motion on other storms for each training example.
    rng=np.random.default_rng(seed)
    storms=sorted(set(r["storm_id"] for r in rows))
    rng.shuffle(storms)
    folds={sid:i%5 for i,sid in enumerate(storms)}
    fits=[motion_fit([r for r in rows if folds[r["storm_id"]]!=f]) for f in range(5)]
    xx=[];yy=[]; storm_w=[];seasons=[]
    from collections import Counter
    sizes=Counter(r["storm_id"] for r in rows)
    for i,r in enumerate(rows):
        for x in ([r,without_agencies(r)] if i%4==0 else [r]):
            xx.append(indicators(x,fits[folds[r["storm_id"]]]))
            yy.append(float(r["future_wind"])-get(r,"current_wind"))
            storm_w.append(1/math.sqrt(sizes[r["storm_id"]]))
            seasons.append(int(r["SEASON"]))
    xx=np.array(xx)
    mean,scale=xx.mean(axis=0),xx.std(axis=0).clip(.05)
    x=np.column_stack([np.ones(len(xx)),np.clip((xx-mean)/scale,-4,4)])
    changes=np.array(yy)
    levels=np.array([10,20,30,40])
    labels=(changes[:,None]>=levels).astype(float)
    weight=np.array(storm_w)*2**((np.array(seasons)-2015)/22)
    weight/=weight.mean()
    nets=[]
    # Shared hidden units receive direct gradients from both the 24-hour change
    # and the 10/20/30/40 kt event labels; imbalance weights are train-only.
    for i in range(5):
        units=16
        wh=rng.normal(0,.45/math.sqrt(x.shape[1]),(x.shape[1],units))
        wo=rng.normal(0,.1,(units+1,5))
        m=[np.zeros_like(wh),np.zeros_like(wo)];v=[np.zeros_like(wh),np.zeros_like(wo)]
        up=0
        for epoch in range(65):
            order=rng.permutation(len(x))
            for offset in range(0,len(x),96):
                ix=order[offset:offset+96]
                h=np.tanh(x[ix]@wh)
                h1=np.column_stack([np.ones(len(h)),h])
                raw=h1@wo
                p=1/(1+np.exp(-np.clip(raw[:,:4],-35,35)))
                err=(p-labels[ix])*(1+labels[ix]*2.0)*np.array([.18,.23,.5,.17])
                grad=np.column_stack([err,.28*np.clip(raw[:,4]-changes[ix]/18,-1,1)])
                grad*=weight[ix,None]/weight[ix].sum()
                gw=x[ix].T@((grad@wo[1:].T)*(1-h*h))+.0015*wh
                go=h1.T@grad+.0015*wo
                up+=1
                for j,(par,g) in enumerate([(wh,gw),(wo,go)]):
                    m[j]=.9*m[j]+.1*g
                    v[j]=.999*v[j]+.001*g*g
                    par-=.002/(1+epoch/50)*(m[j]/(1-.9**up))/(np.sqrt(v[j]/(1-.999**up))+1e-8)
        nets.append(dict(hidden=wh.T.round(8).tolist(),output=wo[:,2].round(8).tolist()))
    return dict(motion=motion,mean=mean.tolist(),scale=scale.tolist(),networks=nets)


def train():
    import numpy as np
    train_rows=input_data({"train"},motion_targets=True)
    dev=input_data({"development"})
    assert not ({r["storm_id"] for r in train_rows}&{r["storm_id"] for r in dev})
    model=load_model("track")
    prior={k:v for k,v in model.items() if k!="precision"}
    fit=fit_networks(train_rows)
    values=np.array([components(r,model,prior,fit)[0] for r in dev])
    y=np.array([int(r["ri"]) for r in dev],dtype=bool)
    old=sum(y & (values[:,4]>=.12))
    strict=json.loads((HERE/"release/precision_results.json").read_text())["metrics"]["development"]["new"]["fp"]
    # Prespecified profiles. Prefer the one that attains both anchors. If none
    # do, select the best worst relative attainment. Positive scores avoid
    # assigning credit for silently predicting no events.
    configs=[(1,0,0,0,0),(0,1,0,0,0),(0,0,1,0,0),(0,0,0,1,0),(0,0,0,0,1),
             (.25,.25,.25,.25,0),(0,.5,.5,0,0),(0,.25,.5,.25,0),(.25,0,.5,.25,0),
             (0,.25,.25,.5,0),(.25,.5,.25,0,0),(0,.5,.25,0,.25)]
    best=None
    sensitive=None
    low_noise=None
    for weights in configs:
        scores=values@weights
        for cut in np.arange(1,100)/200:
            flags=scores>=cut
            tp=int(sum(flags&y));fp=int(sum(flags&~y))
            rank=(min(tp/old,(strict+1)/(fp+1)),tp/max(1,tp+fp),tp)
            if best is None or rank>best[0]:
                best=rank,dict(weights=list(weights),cut=float(cut),dev_tp=tp,dev_fp=fp)
            if tp>=old and (sensitive is None or (-fp,tp)>sensitive[0]):
                sensitive=((-fp,tp),dict(weights=list(weights),cut=float(cut),dev_tp=tp,dev_fp=fp))
            if fp<=strict and (low_noise is None or (tp,-fp)>low_noise[0]):
                low_noise=((tp,-fp),dict(weights=list(weights),cut=float(cut),dev_tp=tp,dev_fp=fp))
    fit.update(best[1])
    fit["alternatives"]={"recall_first":sensitive[1],"low_noise":low_noise[1]}
    path=HERE/"release/joint_candidate.json.gz"
    path.write_bytes(gzip.compress((json.dumps(fit,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    print(best[1], "development reference",int(old),strict,flush=True)


def alert(values,fit):
    score=sum(a*b for a,b in zip(values,fit["weights"]))
    return score,score>=fit["cut"]


def load_candidate():
    with gzip.open(HERE/"release/joint_candidate.json.gz","rt",encoding="utf-8") as stream:
        return json.load(stream)


def evaluate(split):
    model=load_model("track")
    prior={k:v for k,v in model.items() if k!="precision"}
    fit=load_candidate()
    groups={k:[] for k in ("sensitive","strict","candidate",*fit["alternatives"])}
    for row in input_data({split}):
        values,wind=components(row,model,prior,fit)
        groups["candidate"].append((row,wind,*alert(values,fit)))
        for name,policy in fit["alternatives"].items():
            groups[name].append((row,wind,*alert(values,policy)))
        groups["strict"].append((row,*predict(model,row)))
        groups["sensitive"].append((row,*predict(prior,row)))
    return {k:metrics(rows) for k,rows in groups.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["train","development","test"])
    cmd=parser.parse_args().command
    if cmd=="train":train()
    else:print(json.dumps(evaluate(cmd),indent=2))
