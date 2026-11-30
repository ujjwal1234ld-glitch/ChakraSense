"""Backward-looking summaries from the observations available at one issue time."""
import math
from datetime import timedelta

from coastal import coast_distance

OPTIONAL={"us_wind":(1,200),"us_rmw":(1,300),"imd_ci":(.5,8.5),
          "us_pressure":(850,1050),"imd_dp":(1,150),"us_r34":(1,400)}
AGENCY_HISTORY=("us_age","us_delta_12","ci_delta_12","us_pressure_delta_12","us_r34_delta_12")
ADDITIONAL_STRUCTURE_FIELDS=10


def history_fields(history,t):
    current=history[t]
    recent=sorted(((t-time).total_seconds()/3600,obs) for time,obs in history.items()
                  if t-timedelta(hours=24)<=time<=t)
    def nearest_lag(k,h,slack):
        options=[(abs(age-h),age,obs[k]) for age,obs in recent
                 if age>0 and abs(age-h)<=slack and obs.get(k) is not None]
        if options and current[k] is not None:
            _,age,v=min(options)
            return (current[k]-v)*h/age
        return None
    out={}
    for h in (3,9,18):
        out[f"wind_delta_{h}"]=nearest_lag("current_wind",h,1.5 if h==3 else 3)
    for k in ("lat","lon","land_km"):
        out[k+"_delta_12"]=nearest_lag(k,12,3)
    winds=[obs["current_wind"] for age,obs in recent]
    out["range_24"]=max(winds)-min(winds)
    out["since_change"]=next((age for age,obs in recent if obs["current_wind"]!=winds[0]),24)
    for k in OPTIONAL:
        reports=[(age,obs[k]) for age,obs in recent if obs.get(k) is not None]
        out[k]=reports[0][1] if reports and reports[0][0]<=6 else None
        if k=="us_wind":
            out["us_age"]=reports[0][0] if out[k] is not None else None
        change_name={"us_wind":"us_delta_12","imd_ci":"ci_delta_12",
                     "us_pressure":"us_pressure_delta_12","us_r34":"us_r34_delta_12"}.get(k)
        if change_name is not None:
            old=[(abs(age-12),age,v) for age,v in reports if 9<=age<=15]
            out[change_name]=out[k]-min(old)[2] if out[k] is not None and old else None
    return out


def get(row,key,default=0.):
    v=row.get(key)
    if v is None or str(v).strip().lower() in ("","na","nan","null"):
        return default
    number=float(v)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite")
    if key in OPTIONAL:
        low,high=OPTIONAL[key]
        if not low<=number<=high:
            raise ValueError(f"{key} must be between {low} and {high}")
    return number


def motion_inputs(r):
    """Predict displacement using only the past track, season and present wind."""
    x,y=get(r,"longitude_change_6"),get(r,"latitude_change_6")
    x12=get(r,"lon_delta_12",2*x)/2
    y12=get(r,"lat_delta_12",2*y)/2
    lat=(get(r,"lat")-15)/6
    lon=(get(r,"lon")-78)/12
    w=(get(r,"current_wind")-40)/25
    sin,cos=get(r,"season_sin"),get(r,"season_cos")
    return [1,x,y,x12,y12,lat,lon,w,sin,cos,x*lat,y*lat,x*lon,y*lon,
            x*sin,y*sin,x*cos,y*cos,w*lat,lat*lat,lon*lon,lat*lon,
            max(0,lat),max(0,lon),x*abs(x),y*abs(y)]


def features(r,motion):
    from coastal import predictors
    w=get(r,"current_wind")
    lat,lon=get(r,"lat"),get(r,"lon")
    x=motion_inputs(r)
    dlat,dlon=[sum(a*b for a,b in zip(x,coef)) for coef in motion]
    first=coast_distance(lat,lon)
    land=get(r,"land_km")
    out=predictors(r,"track")
    wet=1.
    for frac in (.5,1.):
        shore=coast_distance(lat+frac*dlat,lon+frac*dlon)
        projected=land+shore-first
        wet=1-math.exp(-max(0,projected)/150)
        out.extend([projected,min(0,projected),wet,w*wet,get(r,"change_12")*wet])
    us=get(r,"us_wind",None)
    diff=0 if us is None else .9*us-w
    ci=get(r,"imd_ci",None)
    radius=get(r,"us_rmw",None)
    out.extend([dlat,dlon,get(r,"wind_delta_3"),get(r,"wind_delta_9"),get(r,"wind_delta_18"),
                get(r,"since_change",12),get(r,"range_24"),get(r,"lat_delta_12"),
                get(r,"lon_delta_12"),get(r,"land_km_delta_12"),diff,diff*wet,
                float(us is not None),get(r,"us_age",6),get(r,"us_delta_12"),
                get(r,"us_delta_12")*wet,0 if radius is None else math.log(radius/30),
                0 if ci is None else ci-3,float(ci is not None),
                get(r,"wind_delta_3")*wet,get(r,"wind_delta_9")*wet,
                (w-35)*wet*get(r,"season_sin"), max(0,w-80)*wet])
    dp=get(r,"imd_dp",None)
    pressure=get(r,"us_pressure",None)
    ci_trend=get(r,"ci_delta_12")
    p_trend=get(r,"us_pressure_delta_12")
    r34=get(r,"us_r34",None)
    out.extend([0 if dp is None else math.sqrt(dp)-w/12,
                0 if pressure is None else pressure-get(r,"current_pressure",1000),
                ci_trend,ci_trend*wet,p_trend,p_trend*wet,
                0 if r34 is None else math.log(r34/60),get(r,"us_r34_delta_12"),
                diff*get(r,"us_delta_12")/20, diff*get(r,"us_age",6)/6])
    return out
