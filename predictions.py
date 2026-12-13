
# generate_predictions.py

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from config import (
    HERE, MASTER_FILE, FILTERED_FILE, RESULTS_FILE,
    FEATURES, MIN_SURVEY
)

# Output file
OUT_FILE = HERE / "predictions_by_grid.csv"

# Keep the same settings as run_models.py
RATIO = 2
N_TREES = 30
ENSEMBLE_SEED = 42

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading grid and species data...")

cells = pd.read_csv(MASTER_FILE)

# Use exactly the same features as the evaluation script
X_all = pd.concat(
    [
        cells[FEATURES],
        pd.get_dummies(
            cells[["soil_type", "land_cover"]],
            dtype=int
        )
    ],
    axis=1
)

X_all = X_all.values

rec = pd.read_csv(
    FILTERED_FILE,
    usecols=["species", "family", "grid_id"],
    low_memory=False
)

results = pd.read_csv(RESULTS_FILE)

# Only generate maps for species that were successfully modelled
results = results[results["status"] == "ok"].copy()

# Presence grid cells for each species
pres_ids = rec.groupby("species")["grid_id"].agg(set)

# Resume if the output file already exists
if OUT_FILE.exists():
    already_done = set(
        pd.read_csv(OUT_FILE, usecols=["species"])["species"].unique()
    )
    print(f"Resuming: {len(already_done)} species already saved.")
else:
    already_done = set()

# Optional centre coordinates for mapping
lon_candidates = [
    "centre_lon", "grid_centre_lon",
    "grid_center_lon", "center_lon"
]
lat_candidates = [
    "centre_lat", "grid_centre_lat",
    "grid_center_lat", "center_lat"
]

lon_col = next((c for c in lon_candidates if c in cells.columns), None)
lat_col = next((c for c in lat_candidates if c in cells.columns), None)

base_columns = [
    "grid_id", "grid_row", "grid_col"
]

if lon_col and lat_col:
    base_columns += [lon_col, lat_col]

# --------------------------------------------------
# MODEL TRAINING AND GRID PREDICTIONS
# --------------------------------------------------

for _, result in results.iterrows():

    sp = result["species"]

    if sp in already_done:
        continue

    print(f"Processing: {sp}")

    if sp not in pres_ids.index:
        continue

    # Label cells for this species
    y_all = cells["grid_id"].isin(pres_ids[sp]).astype(int).to_numpy()

    # Same training-cell selection as run_models.py:
    # retain all presence cells and surveyed non-presence cells
    keep = (
        (y_all == 1) |
        (cells["n_records_all_species"].to_numpy() >= MIN_SURVEY)
    )

    X_train = X_all[keep]
    y_train = y_all[keep]

    if len(np.unique(y_train)) < 2:
        print(f"Skipping {sp}: only one class in training data.")
        continue

    # Thresholds calculated during the existing spatial evaluation
    def get_threshold(model_name):
        value = result.get(f"{model_name}_threshold", 0.5)
        return float(value) if pd.notna(value) else 0.5

    tree_threshold = get_threshold("tree")
    ensemble_threshold = get_threshold("absence_ens")
    forest_threshold = get_threshold("forest")

    # --------------------------------------------------
    # 1. SINGLE DECISION TREE
    # --------------------------------------------------

    tree = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=0
    )

    tree.fit(X_train, y_train)

    tree_score = tree.predict_proba(X_all)[:, 1]

    # --------------------------------------------------
    # 2. ABSENCE ENSEMBLE (30 DECISION TREES)
    # --------------------------------------------------

    rng = np.random.default_rng(ENSEMBLE_SEED)

    pres = np.where(y_train == 1)[0]
    absn = np.where(y_train == 0)[0]

    k = min(len(absn), RATIO * len(pres))

    ensemble_score = np.zeros(len(X_all))

    for i in range(N_TREES):

        selected_absences = rng.choice(
            absn,
            size=k,
            replace=False
        )

        selected = np.concatenate(
            [pres, selected_absences]
        )

        model = DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=i
        )

        model.fit(X_train[selected], y_train[selected])

        ensemble_score += (
            model.predict_proba(X_all)[:, 1] / N_TREES
        )

    # --------------------------------------------------
    # 3. RANDOM FOREST
    # --------------------------------------------------

    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=0
    )

    forest.fit(X_train, y_train)

    forest_score = forest.predict_proba(X_all)[:, 1]

    # --------------------------------------------------
    # SAVE SCORES AND PREDICTED CLASSES
    # --------------------------------------------------

    output = cells[base_columns].copy()

    output["species"] = sp
    output["family"] = result["family"]

    # Decision Tree
    output["tree_score"] = tree_score
    output["tree_threshold"] = tree_threshold
    output["tree_prediction"] = (
        tree_score >= tree_threshold
    ).astype(int)

    # Absence Ensemble
    output["ensemble_score"] = ensemble_score
    output["ensemble_threshold"] = ensemble_threshold
    output["ensemble_prediction"] = (
        ensemble_score >= ensemble_threshold
    ).astype(int)

    # Random Forest
    output["forest_score"] = forest_score
    output["forest_threshold"] = forest_threshold
    output["forest_prediction"] = (
        forest_score >= forest_threshold
    ).astype(int)

    # Append one species at a time
    output.to_csv(
        OUT_FILE,
        mode="a",
        header=not OUT_FILE.exists(),
        index=False
    )

    print(f"Saved predictions for {sp}")

print("\nPrediction generation completed.")
print("Output:", OUT_FILE)
