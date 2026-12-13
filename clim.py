"""Add WorldClim BIO climate columns to the cell table (in memory, no files written).
If a cell's own pixel has no data (sea/coast), the nearest valid pixel within MAX_NEIGHBOUR_KM is used."""
import math
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from config import WORLDCLIM_DIR, MAX_NEIGHBOUR_KM

BIO = {"bio1_annual_mean_temp": "wc2.1_30s_bio_1.tif", "bio4_temp_seasonality": "wc2.1_30s_bio_4.tif",
       "bio5_max_temp_warmest": "wc2.1_30s_bio_5.tif", "bio6_min_temp_coldest": "wc2.1_30s_bio_6.tif",
       "bio12_annual_precip": "wc2.1_30s_bio_12.tif", "bio15_precip_seasonality": "wc2.1_30s_bio_15.tif"}

def _valid(arr, nodata):
    ok = np.isfinite(arr) & (np.abs(arr) < 1e20) & (arr > -9000)
    if nodata is not None:
        ok &= ~np.isclose(arr, nodata)
    return ok

def _km(lon1, lat1, lons2, lats2):
    p1, p2 = np.radians(lat1), np.radians(lats2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lons2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def add_climate(cells):
    srcs = {k: rasterio.open(WORLDCLIM_DIR / f) for k, f in BIO.items()}
    try:
        ref = next(iter(srcs.values()))
        for k, s in srcs.items():
            if s.transform != ref.transform or s.width != ref.width or s.height != ref.height:
                raise ValueError(f'{BIO[k]} does not line up with the other BIO rasters')
        lon, lat = cells.centre_lon.values, cells.centre_lat.values
        n = len(cells)
        vals = {k: np.full(n, np.nan) for k in BIO}
        method = np.array(['direct'] * n, dtype=object)
        dist = np.zeros(n)

        # 1) direct sampling of the cell centre
        ok_all = np.ones(n, bool)
        for k, s in srcs.items():
            v = np.array([x[0] for x in s.sample(zip(lon, lat))], dtype=float)
            ok = _valid(v, s.nodata)
            vals[k][ok] = v[ok]
            ok_all &= ok

        # 2) cells with any missing value: nearest pixel valid in ALL six rasters
        km_lat = 111.32
        px_w, px_h = abs(ref.transform.a), abs(ref.transform.e)
        for i in np.where(~ok_all)[0]:
            row, col = ref.index(lon[i], lat[i])
            rc = int(math.ceil(MAX_NEIGHBOUR_KM / (px_w * max(111.32 * math.cos(math.radians(lat[i])), 1)))) + 1
            rr = int(math.ceil(MAX_NEIGHBOUR_KM / (px_h * km_lat))) + 1
            r0, r1 = max(0, row - rr), min(ref.height, row + rr + 1)
            c0, c1 = max(0, col - rc), min(ref.width, col + rc + 1)
            if r0 >= r1 or c0 >= c1:
                method[i] = 'none'; continue
            win = Window(c0, r0, c1 - c0, r1 - r0)
            data = {k: s.read(1, window=win).astype(float) for k, s in srcs.items()}
            good = np.ones((r1 - r0, c1 - c0), bool)
            for k, s in srcs.items():
                good &= _valid(data[k], s.nodata)
            lr, lc = np.where(good)
            if len(lr) == 0:
                method[i] = 'none'; continue
            xs, ys = rasterio.transform.xy(ref.transform, (lr + r0).tolist(), (lc + c0).tolist(), offset='center')
            d = _km(lon[i], lat[i], np.asarray(xs), np.asarray(ys))
            j = d.argmin()
            if d[j] > MAX_NEIGHBOUR_KM:
                method[i] = 'none'; continue
            for k in BIO:
                vals[k][i] = data[k][lr[j], lc[j]]
            method[i], dist[i] = 'nearest_pixel', d[j]
    finally:
        for s in srcs.values():
            s.close()

    out = cells.copy()
    for k in BIO:
        out[k] = vals[k]
    out['bio4_temp_seasonality'] = out['bio4_temp_seasonality'] / 100.0     # WorldClim stores BIO4 x 100
    out['climate_method'] = method
    out['climate_dist_km'] = dist.round(2)
    print(f"climate: direct {int((method == 'direct').sum())} | nearest pixel {int((method == 'nearest_pixel').sum())}"
          f" | none {int((method == 'none').sum())}")
    return out
