"""24-hour track inference with a development-calibrated false-alarm budget."""
import math
from history_features import OPTIONAL,features,get


def profile(row):
    if get(row,"since_change",None) is None:
        return "summary"
    return "agency" if any(get(row,k,None) is not None for k in OPTIONAL) else "history"


def basis(values,reg):
    z=[max(-5,min(5,(v-m)/s)) for v,m,s in zip(values,reg["mean"],reg["scale"])]
    radial=[math.exp(-sum((v-c)**2 for v,c in zip(z,center))/(.55*len(z))) for center in reg["centers"]]
    return [1.,*z,*radial]


def tree_sum(model,values):
    total=model["base"]
    for tree in model["trees"]:
        node=tree
        while len(node)>1:
            j,cut,left,right=node
            node=left if values[j]<=cut else right
        total+=node[0]
    return total


def logistic(value):
    return 1/(1+math.exp(-max(-40,min(40,value))))


def candidates(row,bundle,previous):
    w,p=previous[:2]
    current=get(row,"current_wind")
    val=features(row,bundle["motion"])
    reg=bundle["regression"]
    x=basis(val,reg)
    wind=current+sum(a*b for a,b in zip(x,reg["wind"]))
    risk=logistic(sum(a*b for a,b in zip(x,reg["ri"])))
    wind_tree=current+tree_sum(bundle["wind_tree"],val)
    risk_tree=logistic(tree_sum(bundle["risk_tree"],val))
    simple=bundle["simple"]
    sx=basis(val,simple)
    simple_wind=current+sum(a*b for a,b in zip(sx,simple["wind"]))
    simple_risk=logistic(sum(a*b for a,b in zip(sx,simple["ri"])))
    winds=[w,wind,wind_tree,simple_wind]
    return [max(0,min(200,v)) for v in winds],[p,risk,risk_tree,simple_risk]


def apply(row,bundle,previous):
    mode=profile(row)
    policy=bundle["policies"][mode]
    if mode=="summary":
        w,p=previous[:2]
    else:
        winds,risks=candidates(row,bundle,previous)
        w=sum(a*b for a,b in zip(policy["wind_weights"],winds))
        p=sum(a*b for a,b in zip(policy["risk_weights"],risks))
    return w,p,p>=policy["threshold"]


def threshold(row,bundle):
    return bundle["policies"][profile(row)]["threshold"]
