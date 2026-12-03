"""Build a compact, past-cycle dynamical intensity guidance table from NCAR RAL A-decks."""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BASE = "https://hurricanes.ral.ucar.edu/repository/data/adecks_open"
AIDS = ("JTWC","NVGM","HWRF","HFSA","HFSB","AVNO","COTC","CTCX","HMON",
        "HWFI","HFAI","HFBI","DSHP","SHIP","DSHA","COAM","GFSO")
FIELDS = ("storm_id","time","aid","cycle","wind_at_origin_kt","wind_at_target_kt")


def download(code):
    year = code[-4:]
    fname = "a"+code.lower()+".dat"
    urls = [f"{BASE}/{year}/{fname}"]
    if int(year) >= 2024:
        urls.insert(0,f"{BASE}/{fname}")
    urls.append(f"https://hurricanes.ral.ucar.edu/realtime/plots/northindian/{year}/{code.lower()}/{fname}")
    errors = []
    for url in urls:
        try:
            request = Request(url, headers={"User-Agent":"ChakraSense-research/1.0"})
            with urlopen(request,timeout=25) as response:
                data = response.read(45_000_001)
                if len(data)>45_000_000:
                    raise ValueError("Oversized guidance file")
                body = data.decode("ascii",errors="replace")
                if not any(decks(body,code).values()):
                    errors.append("No eligible forecast aids at "+url)
                    continue
                return url,body,""
        except (HTTPError,URLError,TimeoutError) as error:
            errors.append(str(error))
    return "", "", " / ".join(errors)


def decks(text, code):
    cycles = defaultdict(lambda:defaultdict(dict))
    for line in text.splitlines():
        cols = [s.strip() for s in line.split(",")[:9]]
        if len(cols)<9 or cols[4] not in AIDS or cols[0]+cols[1]!=code[:4]:
            continue
        try:
            hour,wind = int(cols[5]),int(cols[8])
            cycle = datetime.strptime(cols[2],"%Y%m%d%H").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if 0<=hour<=72 and 5<=wind<=200:
            series = cycles[cols[4]][cycle]
            if hour in series and series[hour]!=wind:
                series[hour] = None  # Conflicting duplicates cannot support this lead.
            else:
                series[hour] = wind
    return cycles


def interpolate(series, lead):
    if lead in series:
        return series[lead]
    lo = max((h for h in series if h<lead),default=-1000)
    hi = min((h for h in series if h>lead),default=1000)
    if hi-lo>12 or series.get(lo) is None or series.get(hi) is None:
        return None
    return series[lo]+(series[hi]-series[lo])*(lead-lo)/(hi-lo)


def match(cycles, issue):
    for aid, times in cycles.items():
        for cycle in sorted(times,reverse=True):
            age = (issue-cycle).total_seconds()/3600
            # Only use older runs. Initialization is known, exact receipt is not.
            if age < (6 if aid == "JTWC" else 12):
                continue
            if age>30:
                break
            start,end = (interpolate(times[cycle],age+h) for h in (0,24))
            if start is not None and end is not None:
                yield aid,cycle.isoformat(),start,end
                break


def collect(outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    with (HERE/"data/atcf_storm_ids.csv").open() as f:
        ids = {r["storm_id"]:r["atcf_id"] for r in csv.DictReader(f)}
    # NOAA STAR storm identifiers for the two separate IMD bulletin replays.
    ids.update(Arnab="IO022026", Murasu="IO042026")
    windows = defaultdict(list)
    with (HERE/"data/track_samples.csv").open() as f:
        for row in csv.DictReader(f):
            if row["storm_id"] in ids:
                windows[row["storm_id"]].append(row["time"])
    with (HERE/"data/imd_bulletins_2026.csv").open() as stream:
        for row in csv.DictReader(stream):
            windows[row["storm"]].append(row["observed_utc"])
    def process(sid):
        source,body,error = download(ids[sid])
        parsed = decks(body,ids[sid])
        rows = [(sid, time, *entry) for time in windows[sid]
                for entry in match(parsed,datetime.fromisoformat(time))]
        return rows, {"storm_id":sid,"atcf_id":ids[sid],"source":source,"error":error,"rows":len(rows)}
    combined = []
    sources = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows,source in pool.map(process,sorted(windows)):
            combined.extend(rows)
            sources.append(source)
    if not combined:
        raise RuntimeError("No guidance recovered. First errors: "+str(sources[:3]))
    s = io.StringIO()
    writer = csv.writer(s,lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(combined)
    (outdir/"guidance.csv.gz").write_bytes(gzip.compress(s.getvalue().encode(),mtime=0))
    (outdir/"sources.json").write_text(json.dumps(sources,indent=2)+"\n")
    print("Matched",len(combined),"aid-window rows,",sum(r["rows"]>0 for r in sources),"storms.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("outdir",type=Path)
    collect(p.parse_args().outdir)
