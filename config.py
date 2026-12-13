"""All paths and settings in ONE place. Edit only this file."""
from pathlib import Path

# ---- where things are ----------------------------------------------------
MAIN_FILE     = Path('/Users/tabichoaffangha/Desktop/sdm project/final_project/exc_soil_crct_with_soil.csv')
WORLDCLIM_DIR = Path('/Users/tabichoaffangha/Desktop/sdm project/final_project/worldclim_30s')   # folder with wc2.1_30s_bio_*.tif

HERE  = Path(__file__).resolve().parent          # the folder this file lives in (e.g. WEEK8)
CACHE = HERE / 'cache'                           # downloads + caches live here (one folder)
CACHE.mkdir(exist_ok=True)

# ---- the only output files -------------------------------------------------
FILTERED_FILE = HERE / 'main_filtered.csv'       # species with enough records + grid ids
MASTER_FILE   = HERE / 'master_cells.csv'        # one row per cell, all environment columns
DROPPED_FILE  = HERE / 'master_dropped.csv'      # cells removed because data was missing (with reason)
RESULTS_FILE  = HERE / 'results_all_species.csv' # model scores, one row per species

# ---- settings ------------------------------------------------------------
CELL            = 5000     # grid cell size in metres
MIN_RECORDS     = 20       # species with fewer records than this are removed
MAX_UNCERT_M    = None     # e.g. 5000 = drop records whose coordinate uncertainty is above 5 km (None = off)
MIN_SURVEY      = 10       # a cell needs this many records (ALL species) to count as surveyed
MIN_PRES_CELLS  = 20       # species need this many presence cells to be modelled
THRESHOLD       = 'auto'   # 'auto' = best cutoff chosen from the TRAINING data (max TSS); or a fixed number like 0.5
MAX_NEIGHBOUR_KM = 10.0    # climate: search radius when a cell has no climate pixel

FEATURES = ["bio1_annual_mean_temp", "bio4_temp_seasonality", "bio5_max_temp_warmest",
            "bio6_min_temp_coldest", "bio12_annual_precip", "bio15_precip_seasonality",
            "elevation_m", "dist_to_water_m", "soil_ph", "soil_carbon"]   # no lat/lon