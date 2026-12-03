"""Compare complete, matched track windows under the frozen alert policy."""
import json
from collections import defaultdict

from evaluate_coastal import metrics
from history_features import OPTIONAL,AGENCY_HISTORY
from precision_model import profile,threshold
from predict import HERE,load_model,predict
from track_history import input_data


def evaluate(splits=("development","test")):
    rows=input_data(set(splits))
    model=load_model("track")
    archived={k:v for k,v in model.items() if k!="precision"}
    groups=defaultdict(lambda:defaultdict(list))
    replay=[]
    usage=defaultdict(lambda:defaultdict(int))
    for row in rows:
        split=row["split"]
        basic={**row,**dict.fromkeys((*OPTIONAL,*AGENCY_HISTORY))}
        summary={**basic,"since_change":None}
        usage[split][profile(row)]+=1
        for name,inputs,bundle in [("prior",row,archived),("new",row,model),
                                  ("basic_history",basic,model),("legacy_columns",summary,model)]:
            w,p,flag=predict(bundle,inputs)
            groups[split][name].append((row,w,p,flag))
            if split=="test" and name=="new":
                replay.append([row["storm_id"],row["time"][:16],float(row["current_wind"]),w,
                               float(row["future_wind"]),int(row["ri"]),p,flag,
                               threshold(row,model["precision"])])
    report={s:{k:metrics(v) for k,v in methods.items()} for s,methods in groups.items()}
    return {"metrics":report,"input_profiles":dict(usage)},replay


if __name__=="__main__":
    print(json.dumps(evaluate()[0],indent=2))
