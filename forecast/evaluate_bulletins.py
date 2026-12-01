"""Replay dated IMD observations using only information published by each cutoff."""
import csv
import io
import json
from collections import defaultdict
from datetime import timedelta
from statistics import mean

from coastal import coast_distance
from joint_ri import alert,components,load_candidate
from observations import latest,timestamp
from predict import HERE,load_model,predict


def midpoint(row):
    return (float(row["wind_low_kt"])+float(row["wind_high_kt"]))/2


def row_at_publication(records,issue):
    obs_time=timestamp(issue["observed_utc"])
    release=timestamp(issue["published_utc"])
    history=[r for r in records if r["storm"]==issue["storm"] and r["lat"] and r["lon"]
             and timestamp(r["observed_utc"])<=obs_time and timestamp(r["published_utc"])<=release]
    s=io.StringIO()
    w=csv.writer(s)
    w.writerow(["time","current_wind","lat","lon","land_km","current_pressure"])
    for r in history:
        lat,lon=float(r["lat"]),float(r["lon"])
        w.writerow([r["observed_utc"],midpoint(r),lat,lon,max(0,coast_distance(lat,lon)),r["pressure"]])
    issued,row=latest(io.StringIO(s.getvalue()))
    if issued!=obs_time:
        raise ValueError("Latest available measurement differs from the requested origin")
    return row


def summarize(rows):
    statuses=[r for r in rows if r["ri_observed"] is not None]
    result={"windows":len(rows),"ri_scored":len(statuses),"ri_ambiguous":len(rows)-len(statuses),
            "ri_windows":sum(r["ri_observed"] for r in statuses),
            "actual_lead_hours_range":[min(r["lead_h"] for r in rows),max(r["lead_h"] for r in rows)]}
    for method in ("persistence","sensitive","strict","balanced","recall_first","low_noise"):
        wind_method="balanced" if method in ("recall_first","low_noise") else method
        errors=[abs(r[wind_method+"_wind"]-r["valid_midpoint"]) for r in rows]
        counts={}
        if method!="persistence":
            counts={name:sum(r["ri_observed"]==truth and r[method+"_flag"]==flag for r in statuses)
                    for name,truth,flag in [("tp",True,True),("fp",False,True),("fn",True,False),("tn",False,False)]}
        result[method]={"mae_to_wind_midpoint":mean(errors),"within_10kt":sum(e<=10 for e in errors)/len(errors),**counts}
    official=[r for r in rows if r["official_midpoint"] is not None]
    if official:
        result["matched_issued_guidance"]={"windows":len(official),
            **{k:mean(abs(r[k]-r["valid_midpoint"]) for r in official)
               for k in ("balanced_wind","official_midpoint","persistence_wind")}}
    return result


def evaluate():
    with (HERE/"data/imd_bulletins_2026.csv").open(newline="") as stream:
        records=list(csv.DictReader(stream))
    by_key={(r["storm"],timestamp(r["observed_utc"])):r for r in records}
    if len(by_key)!=len(records):raise ValueError("Duplicate bulletin observation")
    model=load_model("track")
    prior={k:v for k,v in model.items() if k!="precision"}
    candidate=load_candidate()
    details=[]
    for (name,t),r in by_key.items():
        valid=t+timedelta(hours=24)
        truth=by_key.get((name,valid))
        if not truth or not r["lat"] or timestamp(r["published_utc"])>=valid:continue
        row=row_at_publication(records,r)
        w0,_,f0=predict(prior,row)
        w1,_,f1=predict(model,row)
        values,w2=components(row,model,prior,candidate)
        score,flag=alert(values,candidate)
        lower=float(truth["wind_low_kt"])-float(r["wind_high_kt"])
        upper=float(truth["wind_high_kt"])-float(r["wind_low_kt"])
        label=True if lower>=30 else False if upper<30 else None
        details.append(dict(storm=name,observed_utc=r["observed_utc"],published_utc=r["published_utc"],
            valid_utc=valid.isoformat(),lead_h=(valid-timestamp(r["published_utc"])).total_seconds()/3600,
            persistence_wind=midpoint(r),sensitive_wind=w0,sensitive_flag=f0,strict_wind=w1,strict_flag=f1,
            balanced_wind=w2,balanced_flag=flag,balanced_score=score,valid_midpoint=midpoint(truth),ri_observed=label,
            official_midpoint=float(r["official_24h_mid_kt"]) if r["official_24h_mid_kt"] else None,
            **{name+"_flag":alert(values,policy)[1] for name,policy in candidate["alternatives"].items()}))
    groups=defaultdict(list)
    for row in details:groups[row["storm"]].append(row)
    return {"all":summarize(details),"by_storm":{n:summarize(g) for n,g in groups.items()}},details


if __name__=="__main__":
    print(json.dumps(evaluate()[0],indent=2))
