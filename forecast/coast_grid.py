"""Build the regional half-degree land-distance grid from Natural Earth 1:110m land.

Input: natural-earth-vector/geojson/ne_110m_land.geojson, public domain.
Values are approximate signed km to the coastline (negative inland).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def grid(source):
    lon, lat = np.meshgrid(np.arange(38, 108.5, .5), np.arange(-2, 38.5, .5))
    coslat = np.cos(np.radians(lat))
    closest = np.full(lat.shape, 1e6)
    land = np.zeros(lat.shape, dtype=bool)
    for feature in json.loads(source.read_text(encoding="utf-8"))["features"]:
        g = feature["geometry"]
        polygons = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for polygon in polygons:
            shell = np.array(polygon[0])
            if shell[:, 0].max() < 25 or shell[:, 0].min() > 120 or shell[:, 1].max() < -15 or shell[:, 1].min() > 50:
                continue
            inside = np.zeros(lat.shape, dtype=bool)
            for ring in polygon:
                for (x,y),(u,v) in zip(ring,ring[1:]):
                    if y != v:
                        inside ^= ((y>lat)!=(v>lat)) & (lon < (u-x)*(lat-y)/(v-y)+x)
                    if max(x,u)<25 or min(x,u)>120 or max(y,v)<-15 or min(y,v)>50:
                        continue
                    dx,dy=(u-x)*coslat,v-y
                    a,b=(lon-x)*coslat,lat-y
                    t=np.clip((a*dx+b*dy)/np.maximum(dx*dx+dy*dy,1e-12),0,1)
                    closest=np.minimum(closest,np.hypot(a-t*dx,b-t*dy)*111.2)
            land |= inside
    return np.rint(np.where(land,-closest,closest)).astype(int).tolist()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geojson",type=Path)
    args=parser.parse_args()
    output=Path(__file__).resolve().parent/"data/coast_grid.json"
    output.write_text(json.dumps(grid(args.geojson),separators=(",",":"))+"\n")
