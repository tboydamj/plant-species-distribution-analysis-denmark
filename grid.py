"""The 5 km grid over Denmark. Used by every other script (built in memory, no files)."""
import io, requests
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box, Point
from pyproj import Transformer
from config import CELL, CACHE

OUTLINE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
_OUT_CACHE = CACHE / 'denmark_outline.geojson'

def _denmark():
    if not _OUT_CACHE.exists():                      # big world file is downloaded once, only Denmark is kept
        r = requests.get(OUTLINE, timeout=300); r.raise_for_status()
        world = gpd.read_file(io.BytesIO(r.content))
        world[world['ADMIN'] == 'Denmark'][['geometry']].to_file(_OUT_CACHE, driver='GeoJSON')
    return gpd.read_file(_OUT_CACHE).set_crs(4326, allow_override=True).to_crs(32632)

dk = _denmark()
minx, miny, maxx, maxy = dk.total_bounds
X0, Y0 = np.floor(minx / CELL) * CELL, np.floor(miny / CELL) * CELL
ncols, nrows = int(np.ceil((maxx - X0) / CELL)), int(np.ceil((maxy - Y0) / CELL))
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
to_ll  = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

dk_land = dk.geometry.union_all()

'''How to check whether dropped/out of Grid points are on islands vs sea'''
def classify_points_land_vs_sea(df, lon='decimalLongitude', lat='decimalLatitude', land_geom=dk_land, buffer_m=0.0):
    """Return a copy of df with `x_32632`, `y_32632`, `in_bbox`, and `on_land` (includes mainland & islands in land_geom)."""
    out = df.dropna(subset=[lon, lat]).copy()
    x, y = to_utm.transform(out[lon].values, out[lat].values)
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    col = np.floor((x_arr - X0) / CELL).astype(int)
    row = np.floor((y_arr - Y0) / CELL).astype(int)

    out['x_32632'] = x_arr
    out['y_32632'] = y_arr
    out['in_bbox'] = pd.Series(col).between(0, ncols - 1).values & pd.Series(row).between(0, nrows - 1).values

    target_geom = land_geom.buffer(buffer_m) if buffer_m > 0 else land_geom
    pts = gpd.GeoSeries([Point(px, py) for px, py in zip(x_arr, y_arr)], crs=32632, index=out.index)
    out['on_land'] = pts.intersects(target_geom).values
    return out

def assign_grid(df, lon='decimalLongitude', lat='decimalLatitude'):
    """Add grid_row, grid_col, grid_id to a table of records. Records outside the grid are dropped."""
    df = df.dropna(subset=[lon, lat]).copy()
    x, y = to_utm.transform(df[lon].values, df[lat].values)
    df['grid_col'] = np.floor((np.asarray(x) - X0) / CELL).astype(int)
    df['grid_row'] = np.floor((np.asarray(y) - Y0) / CELL).astype(int)
    ok = df.grid_col.between(0, ncols - 1) & df.grid_row.between(0, nrows - 1)
    if (~ok).any():
        print(f'  {int((~ok).sum())} records fall outside the grid and were dropped')
    df = df[ok].copy()
    df['grid_id'] = df.grid_row * ncols + df.grid_col + 1
    return df

def land_cells(extra_ids=()):
    """Every cell touching Denmark's land, plus any cell in extra_ids (cells that hold a record)."""
    cells = gpd.GeoDataFrame(
        [(r * ncols + c + 1, r, c, box(X0 + c * CELL, Y0 + r * CELL, X0 + (c + 1) * CELL, Y0 + (r + 1) * CELL))
         for r in range(nrows) for c in range(ncols)],
        columns=['grid_id', 'grid_row', 'grid_col', 'geometry'], crs=32632)
    keep = cells.intersects(dk.geometry.union_all()) | cells.grid_id.isin(set(extra_ids))
    out = pd.DataFrame(cells[keep].drop(columns='geometry')).reset_index(drop=True)
    out['centre_lon'], out['centre_lat'] = to_ll.transform(X0 + (out.grid_col.values + 0.5) * CELL,
                                                           Y0 + (out.grid_row.values + 0.5) * CELL)
    return out
