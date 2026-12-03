"""Research wind and RI estimates using earlier numerical forecasts and agency advisories."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from collect_guidance import AIDS, FIELDS
from history_features import get
from joint_ri import alert, components, load_candidate
from observations import latest, timestamp
from precision_model import logistic, threshold
from predict import HERE, load_model

POLICY = HERE / "release/guided_policy.json"
GUIDANCE = HERE / "data/guidance.csv.gz"


def read_guidance(stream):
    """Each entry contains wind forecast by one earlier cycle for issue time and issue + 24 h."""
    table = {}
    reader = csv.DictReader(stream)
    if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames) or not set(FIELDS)<=set(reader.fieldnames):
        raise ValueError("The earlier forecasts CSV needs the six column names shown in the form.")
    for r in reader:
        if None in r or any(not (r.get(key) or "").strip() for key in FIELDS):
            raise ValueError("Each earlier forecast needs all six values and a valid storm ID.")
        aid = r["aid"].strip()
        issue,cycle = timestamp(r["time"]),timestamp(r["cycle"])
        start,end = [float(r[k]) for k in ("wind_at_origin_kt","wind_at_target_kt")]
        age = (issue-cycle).total_seconds()/3600
        sid = r["storm_id"].strip()
        published = (r.get("published_utc") or "").strip()
        if published and not cycle<=timestamp(published)<=issue:
            raise ValueError("Advisory was unavailable at the forecast origin")
        if (not sid or aid not in AIDS or not (6 if aid=="JTWC" else 12)<=age<=30
                or not all(math.isfinite(v) and 5<=v<=200 for v in (start,end))):
            raise ValueError("Invalid forecast aid, cycle age, wind or storm ID")
        key = (sid,issue)
        bucket = table.setdefault(key,{})
        if aid in bucket:
            raise ValueError("Duplicate forecast aid for a storm and issue time")
        bucket[aid] = start,end,age
    return table


def released_guidance():
    archive = HERE/"data/advisories.csv.gz"
    if not GUIDANCE.exists() or not archive.exists():
        raise FileNotFoundError("Restore guidance.csv.gz and advisories.csv.gz from the research archive. See GUIDANCE_VALIDATION.md.")
    with gzip.open(GUIDANCE,"rt") as stream:
        result = read_guidance(stream)
    with gzip.open(archive,"rt") as stream:
        issued = read_guidance(stream)
    for key,aids in issued.items():
        bucket = result.setdefault(key,{})
        for aid,value in aids.items():
            if aid not in bucket or value[2]<=bucket[aid][2]:
                bucket[aid] = value
    return result


def base_forecasts(row, model, joint):
    prior = {k:v for k,v in model.items() if k!="precision"}
    vals,wind = components(row,model,prior,joint)
    balanced_score,balanced_flag = alert(vals,joint)
    return (wind,vals[0],vals[0]>=threshold(row,model["precision"]),balanced_score,balanced_flag)


def features(row, aids):
    if not aids:
        return None
    w = get(row,"current_wind")
    means = lambda group: [median(col) for col in zip(*group)]
    dynamical = [v for k,v in aids.items() if k!="JTWC"]
    all_aids = means(list(aids.values()))
    advisory = aids.get("JTWC")
    # Joint Typhoon Warning Center and model winds can differ systematically
    # from IMD winds. Both raw levels and predicted changes enter calibration.
    consensus = means(dynamical) if dynamical else advisory
    main = advisory or consensus
    def vector(g):
        start,end,age = g
        return [(end-start)/20,(end-w)/25,(start-w)/20,(age-12)/12]
    gap = get(row,"us_wind",w)-w
    return [1.,*vector(main),*vector(consensus),*vector(all_aids),
            float(advisory is not None),float(bool(dynamical)),(w-45)/30,gap/15,
            get(row,"change_6")/10,get(row,"change_12")/15,
            math.exp(-get(row,"land_km")/150),get(row,"lat")/20,
            float(advisory is not None)*(main[1]-main[0])/20]


def estimates(row, aids, base, fit):
    x = features(row,aids)
    if x is None:
        return None
    w = get(row,"current_wind")
    model_delta = sum(a*b for a,b in zip(x,fit["wind"]))
    expected_ri = logistic(sum(a*b for a,b in zip(x,fit["risk"])))
    g = aids.get("JTWC")
    if g is None:
        g = [median(k) for k in zip(*aids.values())]
    # An independent physical estimate uses the prior-cycle change and level.
    phys_delta = .5*(.9*g[1]-w)+.5*.9*(g[1]-g[0])
    return ([base[0],w+model_delta,w+phys_delta],
            [expected_ri,logistic((model_delta-26)/8),logistic((phys_delta-26)/8),
             base[3],base[1],logistic((base[0]-w-26)/8)])


def output(base, est, policy):
    if est is None:
        if policy["fallback"]=="calibrated":
            score = sum(a*b for a,b in zip((base[1],base[3]),policy["fallback_weights"]))
            return base[0],score,score>=policy["fallback_cut"]
        return base[:3] if policy["fallback"]=="strict" else (base[0],base[3],base[4])
    winds,risks = est
    wind = max(0.,min(200.,sum(a*b for a,b in zip(winds,policy["wind_weights"]))))
    score = sum(a*b for a,b in zip(risks,policy["risk_weights"]))
    return wind,score,score>=policy["cut"]


def compare_stream(track, table, policy_names):
    ids = {(r.get("storm_id") or "").strip() for r in csv.DictReader(track)}
    if len(ids)!=1 or "" in ids:
        raise ValueError("Include one identical storm_id in all track observations")
    track.seek(0)
    issue,row = latest(track)
    aids = table.get((ids.pop(),issue),{})
    base = base_forecasts(row,load_model("track"),load_candidate())
    fit = json.loads(POLICY.read_text())
    estimate = estimates(row,aids,base,fit)
    variants = {}
    for name in policy_names:
        policy = fit[name]
        wind,score,flag = output(base,estimate,policy)
        variants[name] = dict(issue_utc=issue.isoformat(),aids=sorted(aids),policy=name,
                              fallback_used=None if aids else policy["fallback"],
                              forecast_wind_kt=wind,ri_flag=flag,ri_score=score)
    return variants


def forecast_file(track, guidance, policy_name="joint"):
    if guidance is None:
        table = released_guidance()
    else:
        with guidance.open(encoding="utf-8-sig",newline="") as f:
            table = read_guidance(f)
    with track.open(encoding="utf-8-sig",newline="") as f:
        return compare_stream(f,table,(policy_name,))[policy_name]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--guidance",type=Path,help="CSV of forecast aids for the observation time")
    source.add_argument("--archive",action="store_true",help="Replay using the restored historical guidance archive")
    p.add_argument("--policy",choices=("joint","budget","detection","allocated"),default="joint")
    args=p.parse_args()
    print(json.dumps(forecast_file(args.track,args.guidance,args.policy),indent=2))
