
# app_heatmap.py

import json
import pandas as pd
import streamlit as st
import folium
import branca.colormap as cm

from pyproj import Transformer
from shapely.geometry import box, mapping
from shapely.ops import transform
from streamlit.components.v1 import html

from config import HERE

PREDICTIONS_FILE = HERE / "predictions_by_grid.csv"

st.set_page_config(
    page_title="Plant Species Prediction Maps",
    layout="wide"
)

st.title("Plant Species Distribution – Denmark")
st.caption("5 × 5 km grid-cell prediction scores")

# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(PREDICTIONS_FILE)

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "predictions_by_grid.csv was not found. "
        "Run generate_predictions.py first."
    )
    st.stop()

# Find coordinate columns
lon_candidates = [
    "centre_lon", "grid_centre_lon",
    "grid_center_lon", "center_lon"
]

lat_candidates = [
    "centre_lat", "grid_centre_lat",
    "grid_center_lat", "center_lat"
]

lon_col = next((c for c in lon_candidates if c in df.columns), None)
lat_col = next((c for c in lat_candidates if c in df.columns), None)

if lon_col is None or lat_col is None:
    st.error(
        "Grid centre coordinates were not found in the predictions CSV. "
        "Check the coordinate columns in master_cells.csv."
    )
    st.stop()

# --------------------------------------------------
# SELECT SPECIES
# --------------------------------------------------

species_list = sorted(df["species"].dropna().unique())

selected_species = st.selectbox(
    "Select plant species",
    species_list
)

species_data = df[
    df["species"] == selected_species
].copy()

# --------------------------------------------------
# MAP FUNCTION
# --------------------------------------------------

def create_heatmap(data, score_column, threshold_column, title):

    # Convert cell centres from longitude/latitude
    # to UTM zone 32N (EPSG:32632).
    to_utm = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32632",
        always_xy=True
    )

    to_latlon = Transformer.from_crs(
        "EPSG:32632",
        "EPSG:4326",
        always_xy=True
    )

    features = []

    for _, row in data.iterrows():

        lon = row[lon_col]
        lat = row[lat_col]

        if pd.isna(lon) or pd.isna(lat):
            continue

        x, y = to_utm.transform(lon, lat)

        # Create a 5 km x 5 km square
        polygon_utm = box(
            x - 2500,
            y - 2500,
            x + 2500,
            y + 2500
        )

        polygon_latlon = transform(
            to_latlon.transform,
            polygon_utm
        )

        score = float(row[score_column])
        threshold = float(row[threshold_column])

        prediction = (
            "Potential presence"
            if score >= threshold
            else "Lower predicted suitability"
        )

        features.append({
            "type": "Feature",
            "geometry": mapping(polygon_latlon),
            "properties": {
                "grid_id": str(row["grid_id"]),
                "score": score,
                "score_percent": round(score * 100, 1),
                "prediction": prediction
            }
        })

    geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    centre = [
        data[lat_col].mean(),
        data[lon_col].mean()
    ]

    m = folium.Map(
        location=centre,
        zoom_start=7,
        tiles="OpenStreetMap"
    )

    colour_scale = cm.LinearColormap(
        colors=["#fff7bc", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#8c2d04"],
        vmin=0,
        vmax=1
    )

    colour_scale.caption = "Prediction score (0 = lower, 1 = higher)"

    folium.GeoJson(
        geojson,
        name=title,
        style_function=lambda feature: {
            "fillColor": colour_scale(
                feature["properties"]["score"]
            ),
            "color": "#555555",
            "weight": 0.25,
            "fillOpacity": 0.8
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "grid_id",
                "score_percent",
                "prediction"
            ],
            aliases=[
                "Grid cell:",
                "Prediction score (%):",
                "Model output:"
            ]
        )
    ).add_to(m)

    colour_scale.add_to(m)

    folium.LayerControl().add_to(m)

    return m


# --------------------------------------------------
# DISPLAY THREE MODEL MAPS
# --------------------------------------------------

st.subheader(selected_species)

tab1, tab2, tab3 = st.tabs([
    "Decision Tree",
    "Absence Ensemble",
    "Random Forest"
])

models = [
    (tab1, "tree_score", "tree_threshold", "Decision Tree"),
    (tab2, "ensemble_score", "ensemble_threshold", "Absence Ensemble"),
    (tab3, "forest_score", "forest_threshold", "Random Forest")
]

for tab, score_col, threshold_col, title in models:

    with tab:

        st.write(f"Prediction heat map – {title}")

        map_object = create_heatmap(
            species_data,
            score_col,
            threshold_col,
            title
        )

        html(
            map_object.get_root().render(),
            height=700,
            scrolling=True
        )
