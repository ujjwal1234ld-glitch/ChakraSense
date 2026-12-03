"""Extract original dated observations for the storms in the frozen track benchmark."""
import argparse
import csv
import gzip
import io
from history_features import OPTIONAL
from pathlib import Path

HERE=Path(__file__).resolve().parent
COLUMNS={"current_wind":"NEWDELHI_WIND","lat":"NEWDELHI_LAT","lon":"NEWDELHI_LON",
         "land_km":"DIST2LAND","current_pressure":"NEWDELHI_PRES","us_wind":"USA_WIND",
         "us_rmw":"USA_RMW","imd_ci":"NEWDELHI_CI","us_pressure":"USA_PRES","imd_dp":"NEWDELHI_DP"}


def extract(source):
    with (HERE/"data/track_samples.csv").open() as f:
        storms={r["storm_id"] for r in csv.DictReader(f)}
    rows=[]
    with source.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            sid=r["SID"]
            flags=r["IFLAG"].strip()
            if (sid not in storms or r["TRACK_TYPE"].strip()!="main" or r["BASIN"].strip()!="NI"
                    or flags[5:6] not in ("O","V") or not r["NEWDELHI_WIND"].strip()):
                continue
            data={k:r[v].strip() for k,v in COLUMNS.items()}
            if not 0<=float(data["current_wind"])<=200: continue
            radii=[r["USA_R34_"+q].strip() for q in ("NE","NW","SE","SW")]
            data["us_r34"]=(str(sum(map(float,radii))/4)
                            if all(v and float(v)>=0 for v in radii) else "")
            for k,(low,high) in {"current_pressure":(850,1050),**OPTIONAL}.items():
                if data[k] and not low<=float(data[k])<=high: data[k]=""
            if flags[:1] not in ("O","V"): data["us_wind"]=""
            if flags[:1] not in ("O","V"): data["us_pressure"]=""
            if flags[:1]!="O": data["us_rmw"]=data["us_r34"]=""
            if flags[5:6]!="O": data["imd_ci"]=data["imd_dp"]=""
            rows.append(dict(storm_id=sid,time=r["ISO_TIME"]+"+00:00",**data))
    rows.sort(key=lambda r:(r["storm_id"],r["time"]))
    s=io.StringIO()
    writer=csv.DictWriter(s,fieldnames=["storm_id","time",*COLUMNS,"us_r34"],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (HERE/"data/track_history.csv.gz").write_bytes(gzip.compress(s.getvalue().encode(),mtime=0))
    print(len(rows),"observations")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    extract(parser.parse_args().archive)
