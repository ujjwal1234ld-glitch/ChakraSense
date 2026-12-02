"""Match previously issued JTWC warning messages preserved by GDACS to a known storm."""
import csv
import gzip
import html
import io
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from http.client import HTTPException
from urllib.request import Request, urlopen

from collect_guidance import HERE, interpolate

API = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
HEADER = re.compile(r"\bWTIO\d{2}\s+PGTW\s+(\d{6})\b",re.I)
FORECAST = re.compile(r"(\d+)\s+HRS?,\s*VALID AT:\s*(\d{6})Z.{0,110}?MAX SUSTAINED WINDS\s*[-:]\s*(\d+)\s*KT",re.S)


def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":"ChakraSense historical forecast research"}),timeout=24) as f:
        return f.read(15_000_000).decode("utf-8",errors="replace")


def directory(year):
    entries = {}
    for start,end in [("01-01","06-30"),("07-01","12-31")]:
        url = f"{API}?eventlist=TC&fromdate={year}-{start}&todate={year}-{end}&pagesize=100"
        try:
            for event in json.loads(fetch(url)).get("features",[]):
                props = event["properties"]
                name = " ".join(str(props.get(key) or "") for key in ("name","eventname","description")).upper()
                entries[props["eventid"]] = name
        except (OSError,HTTPException,ValueError,KeyError):
            continue
    return entries


def timestamp_of(raw, anchor):
    day,hour,minute = int(raw[:2]),int(raw[2:4]),int(raw[4:6])
    options = []
    for shift in (-30,0,30):
        month = (anchor.replace(day=15)+timedelta(days=shift)).replace(day=1)
        try:
            options.append(month.replace(day=day,hour=hour,minute=minute,second=0,microsecond=0))
        except ValueError:
            continue
    return min(options,key=lambda d:abs(d-anchor))


def warnings(page, storm_name, anchor):
    page = html.unescape(re.sub(r"<[^>]+>"," ",page)).upper()
    page = re.sub(r"\s+"," ",page)
    chunks = HEADER.split(page)
    cycles = {}
    for raw,block in zip(chunks[1::2],chunks[2::2]):
        block = block.split("NNNN")[0]
        if not re.search(r"SUBJ/\s*TROPICAL CYCLONE\s+[0-9]+[AB]\s*\("+re.escape(storm_name)+r"\)",block):
            continue
        # Reissued or corrected warnings may have reached observers later.
        if "CORRECTED" in block or re.search(r"WARNING NR\s+\d+[A-Z]",block):
            continue
        origin = re.search(r"WARNING POSITION:\s*(\d{6})Z",block)
        present = re.search(r"PRESENT WIND DISTRIBUTION:\s*MAX SUSTAINED WINDS\s*[-:]\s*(\d+)\s*KT",block)
        if not origin or not present:
            continue
        cycle = timestamp_of(origin[1],anchor)
        published = timestamp_of(raw,cycle)
        if not cycle<=published<=cycle+timedelta(hours=12):
            continue
        track = {0:int(present[1])}
        for hour,valid,wind in FORECAST.findall(block):
            h = int(hour)
            if timestamp_of(valid,cycle+timedelta(hours=h))==cycle+timedelta(hours=h) and 0<int(wind)<=200:
                track[h] = int(wind)
        if len(track)>=3:
            cycles.setdefault((cycle,published),[]).append(track)
    # Exclude ambiguous versions of a message at the same publication time.
    return [(c,p,ts[0]) for (c,p),ts in cycles.items() if all(v==ts[0] for v in ts)]


def match(messages,t):
    for cycle,pub,series in sorted(messages,key=lambda m:(m[0],m[1]),reverse=True):
        age = (t-cycle).total_seconds()/3600
        if pub>t or not 6<=age<=30:
            continue
        start,end = (interpolate(series,age+h) for h in (0,24))
        if start is not None and end is not None:
            return cycle,pub,start,end


def collect(outdir):
    with (HERE/"data/gdacs_storms.csv").open() as f:
        storms = list(csv.DictReader(f))
    years = sorted({int(r["first"][:4]) for r in storms if not r.get("event_id")})
    with ThreadPoolExecutor(max_workers=3) as pool:
        directories = dict(zip(years,pool.map(directory,years)))
    windows = defaultdict(list)
    for path,storm_key,time_key in [("track_samples.csv","storm_id","time"),("imd_bulletins_2026.csv","storm","observed_utc")]:
        with (HERE/"data"/path).open() as f:
            for r in csv.DictReader(f):
                windows[r[storm_key]].append(r[time_key])
    def process(r):
        sid,name = r["storm_id"],r["name"]
        year = int(r["first"][:4])
        event_ids = [eid for eid,desc in directories.get(year,{}).items()
                     if re.search(r"\b"+re.escape(name)+r"\b",desc)]
        eid = r.get("event_id") or (event_ids[0] if len(event_ids)==1 else None)
        url = ""
        messages = []
        errors = []
        for host in (["data.gdacs.org","www.gdacs.org"] if eid else []):
            url = f"https://{host}/gts.aspx?eventid={eid}&eventtype=TC"
            try:
                body = fetch(url)
                anchor = datetime.fromisoformat(r["first"]).replace(tzinfo=timezone.utc)
                for alias in name.split(":"):
                    messages.extend(warnings(body,alias,anchor))
                if messages:
                    break
                errors.append("No usable warning at "+host)
            except (OSError,HTTPException) as error:
                errors.append(str(error))
        rows = []
        for time in windows[sid]:
            match_ = match(messages,datetime.fromisoformat(time.replace("Z","+00:00")))
            if match_:
                cycle,pub,start,end = match_
                rows.append([sid,time,"JTWC",cycle.isoformat(),start,end,pub.isoformat(),url])
        return rows,dict(storm_id=sid,source=url,parsed_messages=len(messages),matched_windows=len(rows),
                         notes=errors)
    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(process,storms))
    s = io.StringIO()
    writer = csv.writer(s,lineterminator="\n")
    writer.writerow(["storm_id","time","aid","cycle","wind_at_origin_kt","wind_at_target_kt","published_utc","source"])
    for rows,_ in outcomes:
        writer.writerows(rows)
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"advisories.csv.gz").write_bytes(gzip.compress(s.getvalue().encode(),mtime=0))
    (outdir/"advisory_sources.json").write_text(json.dumps([v for _,v in outcomes],indent=2)+"\n")
    print("Matched",sum(len(v) for v,_ in outcomes),"previously issued advice windows")


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    collect(p.parse_args().directory)
