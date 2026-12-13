"""Add elevation (SRTM 90 m via the free OpenTopoData API). Results are cached in cache/elevation_cache.csv,
so each cell is only ever requested once. Sea cells (no data) get 0 m."""
import time, requests
import pandas as pd
from config import CACHE

API, BATCH = "https://api.opentopodata.org/v1/srtm90m", 100
CACHE_FILE = CACHE / 'elevation_cache.csv'

def _key(df):
    return df.centre_lon.round(5).astype(str) + '_' + df.centre_lat.round(5).astype(str)

def add_elevation(cells):
    cells = cells.copy()
    cells['_key'] = _key(cells)
    cache = pd.read_csv(CACHE_FILE) if CACHE_FILE.exists() else pd.DataFrame(columns=['_key', 'elevation_m'])
    todo = cells.drop_duplicates('_key')
    todo = todo[~todo['_key'].isin(cache['_key'])]
    print(f'elevation: {len(cells)} cells, {len(todo)} not in cache yet')

    new = []
    with requests.Session() as s:
        for start in range(0, len(todo), BATCH):
            b = todo.iloc[start:start + BATCH]
            locs = "|".join(f"{la},{lo}" for lo, la in zip(b.centre_lon, b.centre_lat))
            print(f'  elevation rows {start + 1}-{start + len(b)} of {len(todo)}', flush=True)
            for attempt in range(1, 4):
                try:
                    r = s.get(API, params={"locations": locs}, timeout=60)
                    r.raise_for_status()
                    res = r.json()["results"]
                    if len(res) != len(b):
                        raise ValueError("unexpected number of results")
                    new.append(pd.DataFrame({'_key': b['_key'].values, 'elevation_m': [x.get("elevation") for x in res]}))
                    break
                except Exception as e:
                    if attempt == 3:
                        if new:                                        # keep what we already got
                            pd.concat([cache] + new).to_csv(CACHE_FILE, index=False)
                        raise RuntimeError(f"elevation failed at row {start + 1} - just run again, it resumes") from e
                    print('  retrying:', e); time.sleep(3 * attempt)
            time.sleep(1.1)
    if new:
        cache = pd.concat([cache] + new, ignore_index=True)
        cache.to_csv(CACHE_FILE, index=False)

    cells = cells.merge(cache.drop_duplicates('_key'), on='_key', how='left').drop(columns='_key')
    cells['elevation_m'] = pd.to_numeric(cells['elevation_m'], errors='coerce')
    n_sea = int(cells.elevation_m.isna().sum())
    cells['elevation_m'] = cells['elevation_m'].fillna(0.0)
    print(f'elevation: {n_sea} cells had no data (sea) and were set to 0 m')
    return cells
