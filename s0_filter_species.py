"""STEP 0: remove species with fewer than MIN_RECORDS records from the main file.
Output: ONE file, main_filtered.csv (same columns as the main file + grid_row, grid_col, grid_id)."""
import pandas as pd
from config import MAIN_FILE, FILTERED_FILE, MIN_RECORDS, MAX_UNCERT_M
from grid import assign_grid, classify_points_land_vs_sea

df = pd.read_csv(MAIN_FILE, low_memory=False)
print('records in main file:', len(df), '| species:', df.species.nunique())

df = df.dropna(subset=['species', 'decimalLatitude', 'decimalLongitude'])
if MAX_UNCERT_M is not None and 'coordinateUncertaintyInMeters' in df.columns:
    bad = df.coordinateUncertaintyInMeters > MAX_UNCERT_M          # unknown uncertainty (NaN) is kept
    print(f'dropping {int(bad.sum())} records with uncertainty > {MAX_UNCERT_M} m')
    df = df[~bad]
'''Function to check land sea points'''
diag = classify_points_land_vs_sea(df, buffer_m=100)
outside = diag[~diag['in_bbox']]
if len(outside) > 0:
    print(
        f"  outside grid bbox: {len(outside)} "
        f"(on land/island: {int(outside['on_land'].sum())}, sea/other: {int((~outside['on_land']).sum())})"
    )

'''---'''

df = assign_grid(df)                                               # adds grid_row, grid_col, grid_id

counts = df.species.value_counts()
keep = counts[counts >= MIN_RECORDS].index
out = df[df.species.isin(keep)]

print(f'species with >= {MIN_RECORDS} records: {len(keep)} of {len(counts)} (removed {len(counts) - len(keep)})')
print(f'records kept: {len(out)} of {len(df)}')
out.to_csv(FILTERED_FILE, index=False)
print('saved', FILTERED_FILE)
