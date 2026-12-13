"""STEP 1: build ONE table of grid cells with every environment column. Run once.
Everything happens in memory. Files written: master_cells.csv and master_dropped.csv (only the cells that
had to be removed because climate or soil data was missing, with the reason)."""
import pandas as pd
from config import MAIN_FILE, MASTER_FILE, DROPPED_FILE, FEATURES
import grid
from clim import add_climate
from ele import add_elevation
from dist_to_water import add_water
from soil import add_soil
from land import add_landcover

# 1) survey effort per cell, from ALL species in the main file (also the species we later filter out)
rec = pd.read_csv(MAIN_FILE, usecols=['species', 'decimalLongitude', 'decimalLatitude'], low_memory=False)
rec = grid.assign_grid(rec.dropna(subset=['species']))
effort = rec.groupby('grid_id').agg(n_records_all_species=('species', 'size'),
                                    n_species_in_cell=('species', 'nunique'))

# 2) every land cell (+ any cell holding a record), then add the environment step by step
cells = grid.land_cells(rec.grid_id.unique())
cells = cells.merge(effort, on='grid_id', how='left').fillna({'n_records_all_species': 0, 'n_species_in_cell': 0})
cells[['n_records_all_species', 'n_species_in_cell']] = cells[['n_records_all_species', 'n_species_in_cell']].astype(int)
print(len(cells), 'cells in the grid')

cells = add_climate(cells)
cells = add_elevation(cells)
cells = add_water(cells)
cells = add_soil(cells)
cells = add_landcover(cells)

# 3) ONE place where incomplete cells are removed
need = FEATURES + ['soil_type', 'land_cover']
miss = cells[need].isna()
bad = miss.any(axis=1)
dropped = cells[bad].copy()
dropped['missing'] = miss[bad].apply(lambda r: ','.join(r.index[r]), axis=1)
if len(dropped):
    dropped.to_csv(DROPPED_FILE, index=False)
print(f'removed {int(bad.sum())} cells with missing data '
      f'(they held {int(dropped.n_records_all_species.sum())} records of {len(rec)})')

cells = cells[~bad].reset_index(drop=True)
cells.to_csv(MASTER_FILE, index=False)
print('saved', MASTER_FILE, cells.shape)