"""Add ESA WorldCover land cover. The 3x3 degree tiles are downloaded once into cache/."""
import math, requests
import numpy as np, pandas as pd, rasterio
from config import CACHE

LC = {10: 'forest', 20: 'shrubland', 30: 'grassland', 40: 'cropland', 50: 'urban', 60: 'bare',
      70: 'snow_ice', 80: 'water', 90: 'wetland', 95: 'mangrove', 100: 'moss_lichen'}
URL = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif'

def _download(url, path):
    if path.exists(): return
    print('downloading', path.name, flush=True)
    tmp = path.with_suffix('.part')
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(1 << 20): f.write(chunk)
    tmp.replace(path)

def _tile(lat, lon):
    la, lo = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"

def add_landcover(cells):
    cells = cells.copy()
    tiles = pd.Series([_tile(la, lo) for la, lo in zip(cells.centre_lat, cells.centre_lon)], index=cells.index)
    code = pd.Series(np.nan, index=cells.index)
    for t in tiles.unique():
        idx = tiles.index[tiles == t]
        f = CACHE / f'landcover_{t}.tif'
        _download(URL.format(t=t), f)
        with rasterio.open(f) as src:
            code.loc[idx] = [v[0] for v in src.sample(list(zip(cells.loc[idx, 'centre_lon'], cells.loc[idx, 'centre_lat'])))]
    cells['land_cover_code'] = code
    cells['land_cover'] = code.map(LC).fillna('no_data')              # 0 = sea / no data in WorldCover
    print('landcover:', cells.land_cover.value_counts().to_dict())
    return cells
