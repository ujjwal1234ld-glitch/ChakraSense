"""Reproduce all comparison metrics on the fixed 876 test windows and 36 bulletin pairs."""
import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from datetime import timedelta
from statistics import mean

from agency_history import ARCHIVE, inputs, read_history
from evaluate_bulletins import midpoint, row_at_publication
from evaluate_coastal import metrics
from guided_forecast import POLICY, base_forecasts, estimates, output, released_guidance
from joint_ri import load_candidate
from observations import timestamp
from predict import HERE, load_model
from structure_ri import apply_candidate, load_parameters
from track_history import input_data

REPORT = HERE / "release/guided_results.json"
WINDOWS = HERE / "release/guided_windows.csv.gz"


def bulletin_rows():
    with (HERE/"data/imd_bulletins_2026.csv").open() as f:
        records = list(csv.DictReader(f))
    lookup = {(r["storm"],timestamp(r["observed_utc"])):r for r in records}
    for (storm,time),r in lookup.items():
        valid = time+timedelta(hours=24)
        truth = lookup.get((storm,valid))
        if not truth or not r["lat"] or timestamp(r["published_utc"])>=valid:
            continue
        row = row_at_publication(records,r)
        low = float(truth["wind_low_kt"])-float(r["wind_high_kt"])
        high = float(truth["wind_high_kt"])-float(r["wind_low_kt"])
        row.update(storm_id=storm,time=time.isoformat(),future_wind=midpoint(truth),
                   ri=1 if low>=30 else 0 if high<30 else None)
        yield row


def summarize(group):
    labeled = [entry for entry in group if entry[0]["ri"] is not None]
    result = metrics(labeled)
    errors = [abs(w-float(r["future_wind"])) for r,w,s,f in group]
    result.update(windows=len(group),wind_mae=mean(errors),
                  wind_rmse=math.sqrt(mean(e**2 for e in errors)),
                  within_5kt=mean(e<=5 for e in errors),within_10kt=mean(e<=10 for e in errors),
                  ri_scored=len(labeled))
    return result


def evaluate():
    model = load_model("track")
    joint = load_candidate()
    trained = load_parameters()
    policy = json.loads(POLICY.read_text())
    guidance = released_guidance()
    with gzip.open(ARCHIVE,"rt") as f:
        agency = read_history(f)
    summary, rows = {}, []
    for split,data in [("historical",input_data({"test"})),("bulletins",list(bulletin_rows()))]:
        records = defaultdict(list)
        supported,structured = 0,0
        for row in data:
            storm,t = row["storm_id"],timestamp(row["time"])
            base = base_forecasts(row,model,joint)
            structure = inputs(row,agency.get(storm,{}),t,model["precision"]["motion"])
            observed = float(row["future_wind"])
            aids = guidance.get((storm,t),{})
            supported += bool(aids)
            structured += structure is not None
            estimate = estimates(row,aids,base,policy)
            forecasts = {"strict":base[:3],"balanced":(base[0],base[3],base[4])}
            structure_policies = {"joint":trained,**trained["alternatives"]}
            for name,p in structure_policies.items():
                forecasts["structure_"+name] = apply_candidate(base[:3],float(row["current_wind"]),
                                                              structure,{**trained,**p})
            for name in ("joint","budget","detection","allocated"):
                forecasts["guided_"+name] = output(base,estimate,policy[name])
            detail = dict(split=split,storm_id=storm,time=t.isoformat(),guidance=" ".join(sorted(aids)),
                          agency_structure=structure is not None,observed=observed,ri=row["ri"])
            for name,(wind,score,flag) in forecasts.items():
                records[name].append((row,wind,score,flag))
                detail[name+"_kt"] = format(wind,".8f")
                detail[name+"_flag"] = int(flag)
            rows.append(detail)
        summary[split] = dict(windows=len(data),guidance_windows=supported,structure_windows=structured,
                              models={k:summarize(v) for k,v in records.items()})
    return summary,rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true",help="Write the verification baselines")
    save = p.parse_args().save
    summary,rows = evaluate()
    s = io.StringIO()
    writer = csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if save:
        REPORT.write_text(json.dumps(summary,indent=2)+"\n")
        WINDOWS.write_bytes(gzip.compress(s.getvalue().encode(),mtime=0))
    else:
        expected = json.loads(REPORT.read_text())
        for split,group in summary.items():
            for k in ("windows","guidance_windows","structure_windows"):
                if group[k]!=expected[split][k]:
                    raise ValueError("Changed coverage: "+split+"/"+k)
            for name,observed in group["models"].items():
                for metric,v in observed.items():
                    if not math.isclose(v,expected[split]["models"][name][metric],abs_tol=1e-8,rel_tol=1e-9):
                        raise ValueError("Metric mismatch: "+split+"/"+name+"/"+metric)
        with gzip.open(WINDOWS,"rt",newline="") as f:
            saved = list(csv.DictReader(f))
        actual = list(csv.DictReader(io.StringIO(s.getvalue())))
        if len(saved)!=len(actual):
            raise ValueError("Window count differs")
        for a,b in zip(actual,saved):
            if any((not math.isclose(float(v),float(b[k]),abs_tol=1e-7) if k.endswith("_kt") else v!=b[k])
                   for k,v in a.items()):
                raise ValueError("Window mismatch: "+a["storm_id"]+" "+a["time"])
    for split,group in summary.items():
        print(split,"guidance",group["guidance_windows"],"/",group["windows"])
        for name,m in group["models"].items():
            print(name,m["tp"],m["fp"],round(m["wind_mae"],3))


if __name__=="__main__":
    main()
