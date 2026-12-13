"""
Fast SoilGrids extraction for the cell table (in memory; only cache/soil_cache.csv is written).

Why the old version was slow:
  1. src.sample() on a remote VRT = roughly one HTTP range request per point, per layer (7 layers).
  2. The nodata fallback did another remote window read per patched point.
  3. Everything ran one layer after another, and every species re-queried the same cells.

What this version does:
  1. Cache: results are stored per cell (rounded lon/lat) in soil_cache.csv, so a cell is only ever
     fetched once across ALL species. Species 2, 3, ... are mostly instant.
  2. Block reads: points are grouped by raster block and each block is read ONCE, then sampled
     in memory. Requests scale with occupied blocks, not with points.
  3. Nodata fallback runs on the in-memory block (no extra network).
  4. The 7 layers (3 pH + 3 SOC + WRB) are fetched in parallel threads.
  5. GDAL HTTP settings tuned (HTTP/2 multiplexing, no directory listing, bigger cache).
  6. Every layer is reprojected into that raster's own CRS (see note on WRB below).
"""
import sys, traceback
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor

SG = 'https://files.isric.org/soilgrids/latest/data'
from config import CACHE
CACHE_FILE = CACHE / 'soil_cache.csv'
BLOCK = 1024          # px per read block; lower (256-512) if your cells are very scattered
MAX_PX = 20           # nodata search radius, as before
MAX_WORKERS = 4       # parallel layers; 7 at once can get throttled/time out on some connections

WRB = {0:'Acrisols', 1:'Albeluvisols', 2:'Alisols', 3:'Andosols', 4:'Arenosols', 5:'Calcisols', 6:'Cambisols',
       7:'Chernozems', 8:'Cryosols', 9:'Durisols', 10:'Ferralsols', 11:'Fluvisols', 12:'Gleysols', 13:'Gypsisols',
       14:'Histosols', 15:'Kastanozems', 16:'Leptosols', 17:'Lixisols', 18:'Luvisols', 19:'Nitisols', 20:'Phaeozems',
       21:'Planosols', 22:'Plinthosols', 23:'Podzols', 24:'Regosols', 25:'Solonchaks', 26:'Solonetz',
       27:'Stagnosols', 28:'Umbrisols', 29:'Vertisols'}      # check against the ISRIC legend before reporting names

GDAL_OPTS = dict(
    GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.vrt,.tif',
    GDAL_HTTP_MULTIPLEX='YES',
    GDAL_HTTP_MAX_RETRY='5',
    GDAL_HTTP_RETRY_DELAY='2',
    VSI_CACHE='TRUE',
    VSI_CACHE_SIZE=str(256 * 1024 * 1024),
    CPL_VSIL_CURL_CACHE_SIZE=str(256 * 1024 * 1024),
    GDAL_CACHEMAX=512,            # must be an int for rasterio (MB)
)


def read_layer(path, lons, lats, valid_max=np.inf):
    """Sample one raster at (lon, lat) points. Returns (values, patched_flags)."""
    n = len(lons)
    out = np.full(n, np.nan)
    patched = np.zeros(n, bool)
    with rasterio.Env(**GDAL_OPTS), rasterio.open(path) as src:
        nd = src.nodata
        # reproject into THIS raster's CRS (SoilGrids = Homolosine; don't assume lon/lat)
        try:
            t = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
        except Exception:
            t = Transformer.from_crs('EPSG:4326', 'ESRI:54052', always_xy=True)   # Homolosine, as in your original
        xs, ys = t.transform(np.asarray(lons, float), np.asarray(lats, float))
        xs, ys = np.asarray(xs), np.asarray(ys)
        inv = ~src.transform
        cols = np.floor(inv.a * xs + inv.b * ys + inv.c).astype(int)
        rows = np.floor(inv.d * xs + inv.e * ys + inv.f).astype(int)

        def ok_mask(a):
            m = np.isfinite(a) & (a > -1000) & (a <= valid_max)
            if nd is not None:
                m &= (a != nd)
            return m

        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        df = pd.DataFrame({'i': np.arange(n), 'r': rows, 'c': cols, 'in': inside})
        df = df[df['in']]
        df['blk'] = (df.r // BLOCK).astype(np.int64) * 1_000_000 + (df.c // BLOCK).astype(np.int64)

        for _, g in df.groupby('blk'):
            r0, r1 = g.r.min() - MAX_PX, g.r.max() + MAX_PX + 1
            c0, c1 = g.c.min() - MAX_PX, g.c.max() + MAX_PX + 1
            arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0),
                           boundless=True, fill_value=-32768).astype(float)
            m_all = ok_mask(arr)
            for i, r, c in zip(g.i.values, g.r.values, g.c.values):
                rr, cc = r - r0, c - c0
                if m_all[rr, cc]:
                    out[i] = arr[rr, cc]
                    continue
                sub = m_all[rr - MAX_PX: rr + MAX_PX + 1, cc - MAX_PX: cc + MAX_PX + 1]
                if sub.any():
                    ry, cx = np.where(sub)
                    j = ((ry - MAX_PX) ** 2 + (cx - MAX_PX) ** 2).argmin()
                    out[i] = arr[rr - MAX_PX + ry[j], cc - MAX_PX + cx[j]]
                    patched[i] = True
    return out, patched


def fetch_soil(lons, lats):
    """Fetch all 7 layers in parallel and combine. Returns a DataFrame aligned with lons/lats."""
    jobs = {}
    for prop in ('phh2o', 'soc'):
        for depth in ('0-5cm', '5-15cm', '15-30cm'):
            jobs[(prop, depth)] = (f'{SG}/{prop}/{prop}_{depth}_mean.vrt', np.inf)
    jobs[('wrb', 'mp')] = (f'{SG}/wrb/MostProbable.vrt', 100)

    results = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {k: ex.submit(read_layer, p, lons, lats, vmax) for k, (p, vmax) in jobs.items()}
        for k, f in futs.items():
            try:
                results[k] = f.result()
            except Exception:
                print(f'\n*** FAILED on layer {k}: {jobs[k][0]}', flush=True)
                traceback.print_exc()
                sys.exit(1)
            print('done', k, flush=True)

    weights = {'0-5cm': 5, '5-15cm': 10, '15-30cm': 15}   # thickness weights

    def depth_mean(prop, scale):
        vals = np.vstack([results[(prop, d)][0] for d in weights])
        w = np.array(list(weights.values()))[:, None]
        ok = ~np.isnan(vals)
        tw = (ok * w).sum(0)
        return np.where(tw > 0, np.nansum(vals * w, 0) / np.where(tw > 0, tw, 1), np.nan) / scale

    code = results[('wrb', 'mp')][0]
    res = pd.DataFrame({
        'soil_ph': depth_mean('phh2o', 10),        # stored as pH x 10
        'soil_carbon': depth_mean('soc', 10),      # dg/kg -> g/kg
        'soil_type_code': code,
    })
    res['soil_type'] = pd.Series(code).map(WRB).values
    res['soil_filled'] = np.any([v[1] for v in results.values()], axis=0)
    return res


def make_key(df):
    return df.centre_lon.round(5).astype(str) + '_' + df.centre_lat.round(5).astype(str)


def add_soil(cells):
    cells = cells.copy()
    cells['_key'] = make_key(cells)
    cols = ['_key', 'soil_ph', 'soil_carbon', 'soil_type_code', 'soil_type', 'soil_filled']
    cache = pd.read_csv(CACHE_FILE) if CACHE_FILE.exists() else pd.DataFrame(columns=cols)

    todo = cells.drop_duplicates('_key')
    todo = todo[~todo['_key'].isin(cache['_key'])]
    print(f'soil: {len(cells)} cells, {len(todo)} not in cache yet', flush=True)
    if len(todo):
        new = fetch_soil(todo.centre_lon.values, todo.centre_lat.values)
        new.insert(0, '_key', todo['_key'].values)
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_csv(CACHE_FILE, index=False)

    cells = cells.merge(cache.drop_duplicates('_key'), on='_key', how='left').drop(columns='_key')
    print('soil: patched from nearby pixel:', int(cells.soil_filled.fillna(False).astype(bool).sum()))
    return cells
