"""Issue-time predictors and dependency-free inference for the coastal forecast."""
import json
import math
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def coast_grid():
    return json.loads((HERE / "data/coast_grid.json").read_text())


def coast_distance(lat, lon):
    grid = coast_grid()
    y = min(len(grid)-1, max(0, (lat+2)*2))
    x = min(len(grid[0])-1, max(0, (lon-38)*2))
    i,j = min(int(y),len(grid)-2), min(int(x),len(grid[0])-2)
    a,b = y-i,x-j
    return ((1-a)*((1-b)*grid[i][j]+b*grid[i][j+1])
            + a*((1-b)*grid[i+1][j]+b*grid[i+1][j+1]))


def predictors(row, mode):
    def val(name, default=0):
        raw = row.get(name)
        if raw is None or str(raw).strip().lower() in ("","nan","na","null"):
            return default
        return float(raw)

    track = mode == "track"
    w = val("current_wind")
    lat,lon = val("lat"),val("lon")
    land = val("land_km")
    past = [val(f"change_{h}" if track else f"wind_change_{h}h") for h in (6,12,24)]
    d6,d12,d24 = past
    approach = val("land_change_6" if track else "land_change_6h")
    east,north = val("longitude_change_6"),val("latitude_change_6")
    initial = coast_distance(lat,lon)
    projected = []
    for hours in (12,24):
        if track and val("longitude_change_6",None) is not None and val("latitude_change_6",None) is not None:
            # Anchor the coarse shoreline to the observed distance at issue time.
            shift = coast_distance(lat+north*hours/6,lon+east*hours/6)-initial
        else:
            shift = hours/6*approach
        projected.append(min(1800,max(-400,land+shift)))
    coast = [math.exp(-max(0,d)/150) for d in [land,*projected]]
    wet = 1-coast[-1]
    features = [
        w, max(0,w-40), max(0,w-65), *past, d6-d12/2, d12-d24/2,
        lat,lon,max(0,lat-16), val("season_sin"),val("season_cos"),
        math.log1p(land), approach, *projected,*coast,
        w*coast[0],w*coast[-1],w*wet,d6*wet,d12*wet,
        wet*max(0,w-55),wet*(lat-14),wet*val("season_cos"),
        min(projected[-1],0),min(0,projected[-1])*w/50,
    ]
    if track:
        features.extend([east,north, math.hypot(north,east), val("recent_peak_loss"),
                         math.log1p(max(0,val("hours_since_first"))),
                         val("current_pressure",1000),val("pressure_change_12")])
    else:
        features.extend(val(k) for k in ("IR_centre_mean","IR_std","IR_p10","IR_change",
            "WV_centre_mean","WV_change","IR_core_change_6h","IR_core_change_12h","WV_core_change_6h",
            "IR_core_contrast","core_cold_fraction","core_channel_difference","current_wind_age"))
    return features


def design(row, model):
    features = predictors(row,model["mode"])
    z = [min(5,max(-5,(v-m)/s)) for v,m,s in zip(features,model["mean"],model["scale"])]
    # Gaussian basis functions allow similar historical conditions to share signal.
    for_center = z[:]
    radial = [math.exp(-sum((a-b)**2 for a,b in zip(for_center,center))/len(center))
              for center in model["centers"]]
    return [1.,*z,*radial]


def dot(x,beta):
    return sum(v*b for v,b in zip(x,beta))


def blend(row, base_wind, base_score, model):
    x = design(row,model)
    candidate = min(200.,max(0.,float(row["current_wind"])+dot(x,model["wind"])))
    wind = base_wind + model["wind_share"]*(candidate-base_wind)
    logit = min(40,max(-40,dot(x,model["risk"])))
    prob = 1/(1+math.exp(-logit))
    risk = base_score + model["risk_share"]*(prob-base_score)
    return wind,risk,risk>=model["threshold"]
