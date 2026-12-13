"""Add distance (m) from each cell centre to the nearest river/lake centreline or coast (Natural Earth).
The two zip files are downloaded once into cache/."""
import requests
import pandas as pd, geopandas as gpd
from config import CACHE

BASE = 'https://naciscdn.org/naturalearth/10m/physical/'
FILES = ['ne_10m_rivers_lake_centerlines.zip', 'ne_10m_coastline.zip']

def _get(name):
    p = CACHE / name
    if not p.exists():
        print('downloading', name, flush=True)
        r = requests.get(BASE + name, timeout=300); r.raise_for_status()
        p.write_bytes(r.content)
    return p

def add_water(cells):
    lo0, lo1 = cells.centre_lon.min() - 1.5, cells.centre_lon.max() + 1.5
    la0, la1 = cells.centre_lat.min() - 1.5, cells.centre_lat.max() + 1.5
    parts = []
    for f in FILES:
        g = gpd.read_file(_get(f))
        parts.append(g.cx[lo0:lo1, la0:la1][['geometry']])          # only keep lines near Denmark
    water = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326).to_crs(32632)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(cells.centre_lon, cells.centre_lat), crs=4326).to_crs(32632)
    j = gpd.sjoin_nearest(pts, water, how='left', distance_col='d')
    d = j.groupby(level=0)['d'].min()                                # ties can duplicate rows; keep the smallest
    out = cells.copy()
    out['dist_to_water_m'] = d.reindex(range(len(cells))).values
    print(f'water: distance range {out.dist_to_water_m.min():.0f} - {out.dist_to_water_m.max():.0f} m')
    return out
