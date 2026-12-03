import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# -------------------------------------------------
# PATHS
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
COORDINATE_REFERENCE_FILE = BASE_DIR / "coordinate_reference_app.csv"

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Delivery Time Prediction Dashboard",
    layout="wide"
)

# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.title("Delivery Time Prediction System")
st.caption(
    "Predict the delivery time of perishable vegetables using machine learning models."
)

st.markdown("---")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.header("About This Dashboard")

st.sidebar.write(
    """
This system predicts delivery time using three machine learning models:

• Multiple Linear Regression  
• Random Forest Regression  
• Decision Tree Regression  

Each model is evaluated using:

• **MAE** – Mean Absolute Error  
• **MSE** – Mean Squared Error  
• **RMSE** – Root Mean Squared Error  
• **R² Score** – Model accuracy

The system recommends the model with the **best overall performance**.
"""
)

# -------------------------------------------------
# LOAD MODELS AND COORDINATE REFERENCE
# -------------------------------------------------

@st.cache_resource
def load_models():
    lr = joblib.load(MODEL_DIR / "linear_regression_model.pkl")
    rf = joblib.load(MODEL_DIR / "random_forest_model.pkl")
    dt = joblib.load(MODEL_DIR / "decision_tree_model.pkl")
    return lr, rf, dt


@st.cache_data
def load_coordinate_reference():
    """Load route-distance and coordinate examples from the aligned dataset."""
    required_columns = [
        "route_distance_km",
        "origin_latitude",
        "origin_longitude",
        "destination_latitude",
        "destination_longitude",
    ]

    if not COORDINATE_REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {COORDINATE_REFERENCE_FILE.name}. "
            "Place it in the same folder as app.py."
        )

    reference = pd.read_csv(COORDINATE_REFERENCE_FILE)
    missing = [column for column in required_columns if column not in reference.columns]
    if missing:
        raise ValueError(
            "The coordinate reference file is missing these columns: "
            + ", ".join(missing)
        )

    reference = reference[required_columns].copy()
    reference = reference.apply(pd.to_numeric, errors="coerce").dropna()

    if reference.empty:
        raise ValueError("The coordinate reference file has no usable coordinate records.")

    return reference


def choose_simulated_coordinates(route_distance_km, coordinate_reference, candidates_count=25):
    """
    Randomly select a real coordinate pair from one of the closest training
    records by route distance. The user's entered route distance remains the
    value passed to the model; only the four coordinate fields are sampled.
    """
    reference = coordinate_reference.copy()
    reference["distance_difference"] = (
        reference["route_distance_km"] - float(route_distance_km)
    ).abs()

    nearest_candidates = reference.nsmallest(
        min(candidates_count, len(reference)),
        "distance_difference"
    )

    selected = nearest_candidates.sample(n=1).iloc[0]
    return selected


try:
    lr_model, rf_model, dt_model = load_models()
except FileNotFoundError as exc:
    st.error(
        "The trained model files could not be found. Put the three .pkl files "
        "inside a folder named 'models' beside app.py."
    )
    st.exception(exc)
    st.stop()

try:
    coordinate_reference = load_coordinate_reference()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

# -------------------------------------------------
# MODEL PERFORMANCE METRICS
# -------------------------------------------------

# These are the values originally displayed in your app.
# Update them after evaluating the models retrained on the aligned dataset.
metrics = pd.DataFrame({
    "Model": [
        "Multiple Linear Regression",
        "Random Forest Regression",
        "Decision Tree Regression"
    ],
    "MAE": [2.15, 3.38, 4.79],
    "MSE": [7.67, 37.01, 18.10],
    "RMSE": [2.77, 4.25, 6.08],
    "R2": [0.973, 0.938, 0.873]
})

# -------------------------------------------------
# INPUT SECTION
# -------------------------------------------------

st.subheader("Enter Delivery Information")
st.write("Provide the delivery conditions below to estimate the delivery time.")

col1, col2 = st.columns(2)

# -------------------------------------------------
# COLUMN 1
# -------------------------------------------------

with col1:

    vegetable_type = st.selectbox(
        "Vegetable Type",
        ["Tomatoes", "Potatoes", "Carrots", "Cabbage", "Onions", "Bell Pepper"]
    )

    # Shelf-life mapping from the latest app-aligned dataset
    shelf_life_map = {
        "Tomatoes": 5,
        "Potatoes": 30,
        "Carrots": 21,
        "Cabbage": 14,
        "Onions": 60,
        "Bell Pepper": 7
    }

    default_shelf = shelf_life_map[vegetable_type]

    shelf_life_days = st.number_input(
        "Shelf Life (Days)",
        min_value=1,
        max_value=60,
        value=default_shelf,
        step=1
    )

    st.caption(f"Mapped shelf life for {vegetable_type}: {default_shelf} days")

    time_of_day = st.selectbox(
        "Time of Day",
        [
            "Morning (6:00 AM – 12:00 PM)",
            "Afternoon (12:00 PM – 6:00 PM)",
            "Evening (6:00 PM – 12:00 AM)",
            "Night (12:00 AM – 6:00 AM)"
        ]
    )

    vehicle_type = st.selectbox(
        "Vehicle Type",
        ["Motorcycle 155 CC", "Delivery Van", "Mini Truck"]
    )

    # Newly added: terrain is now manually selected instead of randomized.
    terrain_type = st.selectbox(
        "Terrain Type",
        ["Urban", "Rural", "Mountain"]
    )

# -------------------------------------------------
# COLUMN 2
# -------------------------------------------------

with col2:

    route_distance_km = st.number_input(
        "Route Distance (km)",
        min_value=0.5,
        value=1.0,
        step=0.1
    )

    traffic_density = st.selectbox(
        "Traffic Density",
        ["Low", "Medium", "High"]
    )

    weather_condition = st.selectbox(
        "Weather Condition",
        [
            "Sunny (Clear Skies)",
            "Rainy (Light Rain)",
            "Fog (Low Visibility)",
            "Stormy (Typhoon)"
        ]
    )

    # Newly added: number of stops is now manually selected instead of randomized.
    number_of_stops = st.selectbox(
        "Number of Stops",
        [0, 1, 2, 3],
        format_func=lambda value: f"{value} stop(s)"
    )

# -------------------------------------------------
# SIMULATED, USER-EDITABLE COORDINATES
# -------------------------------------------------

# Keep one simulated coordinate set in session state so it does not change on
# every Streamlit rerun. A new set is generated when route distance changes,
# or when the user clicks the regenerate button.
coordinate_widget_columns = {
    "origin_latitude": "origin_latitude_input",
    "origin_longitude": "origin_longitude_input",
    "destination_latitude": "destination_latitude_input",
    "destination_longitude": "destination_longitude_input",
}


def save_simulated_coordinates(distance_km):
    selected = choose_simulated_coordinates(distance_km, coordinate_reference)
    for source_column, widget_key in coordinate_widget_columns.items():
        st.session_state[widget_key] = float(selected[source_column])
    st.session_state["coordinate_distance_reference"] = float(distance_km)


# Generate an initial coordinate set, or refresh it when the entered distance
# changes. This runs before the coordinate number_input widgets are created.
previous_coordinate_distance = st.session_state.get("coordinate_distance_reference")
if (
    previous_coordinate_distance is None
    or abs(float(previous_coordinate_distance) - float(route_distance_km)) > 1e-9
    or any(key not in st.session_state for key in coordinate_widget_columns.values())
):
    save_simulated_coordinates(route_distance_km)

with st.expander("📍 Simulated Coordinates (You Can Edit These)", expanded=False):
    st.caption(
        "The app initially generates a coordinate pair from a training-data record "
        "with a route distance similar to the value entered above. You can edit any "
        "latitude or longitude below. These are simulated coordinates, not live GPS."
    )

    if st.button("🎲 Generate Another Coordinate Set", key="regenerate_coordinates"):
        # Update values before rendering the number_input widgets on this rerun.
        save_simulated_coordinates(route_distance_km)

    coordinate_col1, coordinate_col2 = st.columns(2)

    with coordinate_col1:
        origin_latitude = st.number_input(
            "Origin Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.000001,
            format="%.6f",
            key="origin_latitude_input"
        )
        destination_latitude = st.number_input(
            "Destination Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.000001,
            format="%.6f",
            key="destination_latitude_input"
        )

    with coordinate_col2:
        origin_longitude = st.number_input(
            "Origin Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.000001,
            format="%.6f",
            key="origin_longitude_input"
        )
        destination_longitude = st.number_input(
            "Destination Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.000001,
            format="%.6f",
            key="destination_longitude_input"
        )

    st.caption(
        f"Coordinates were initially simulated using route distance: "
        f"{route_distance_km:.2f} km. Manual edits are used for the prediction."
    )

# -------------------------------------------------
# PREDICT BUTTON
# -------------------------------------------------

predict = st.button("🚀 Predict Delivery Time")

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

if predict:

    # Use the simulated coordinates currently shown in the editable inputs.
    # If the user changed any value, the edited value is passed to the model.
    input_df = pd.DataFrame({
        "vegetable_type": [vegetable_type],
        "shelf_life_days": [shelf_life_days],
        "time_of_day": [time_of_day],
        "origin_latitude": [origin_latitude],
        "origin_longitude": [origin_longitude],
        "destination_latitude": [destination_latitude],
        "destination_longitude": [destination_longitude],
        "route_distance_km": [route_distance_km],
        "terrain_type": [terrain_type],
        "number_of_stops": [number_of_stops],
        "traffic_density": [traffic_density],
        "weather_condition": [weather_condition],
        "vehicle_type": [vehicle_type]
    })

    # Enforce the exact feature order expected by the trained 13-feature pipelines.
    expected_features = [
        "vegetable_type",
        "shelf_life_days",
        "time_of_day",
        "origin_latitude",
        "origin_longitude",
        "destination_latitude",
        "destination_longitude",
        "route_distance_km",
        "terrain_type",
        "number_of_stops",
        "traffic_density",
        "weather_condition",
        "vehicle_type"
    ]
    input_df = input_df[expected_features]

    pred_lr = max(float(lr_model.predict(input_df)[0]), 0)
    pred_rf = max(float(rf_model.predict(input_df)[0]), 0)
    pred_dt = max(float(dt_model.predict(input_df)[0]), 0)

    st.markdown("---")

    # -------------------------------------------------
    # RESULTS
    # -------------------------------------------------

    st.subheader("Predicted Delivery Time")

    result_col1, result_col2, result_col3 = st.columns(3)

    result_col1.metric("Decision Tree", f"{pred_dt:.2f} minutes")
    result_col2.metric("Multiple Linear Regression", f"{pred_lr:.2f} minutes")
    result_col3.metric("Random Forest", f"{pred_rf:.2f} minutes")

    st.markdown("---")

    # Comparison chart
    prediction_df = pd.DataFrame({
        "Model": ["Multiple Linear Regression", "Random Forest", "Decision Tree"],
        "Prediction": [pred_lr, pred_rf, pred_dt]
    })

    st.subheader("Prediction Comparison")
    st.bar_chart(prediction_df.set_index("Model"))

    with st.expander("View prediction inputs and simulated coordinates"):
        st.dataframe(input_df, use_container_width=True)
        st.caption(
            "The initial coordinate values were sampled from a training-dataset record "
            "among the 25 closest route-distance records. Any manual edits made above "
            "are included in this prediction. Coordinates are simulated, not live GPS."
        )

    st.markdown("---")

# -------------------------------------------------
# 📊 METRIC-BASED RECOMMENDATION
# -------------------------------------------------

st.subheader("📊 Metric-Based Recommendation")

st.title("Model Comparison")
st.dataframe(metrics, use_container_width=True)

metric_best_model = metrics.loc[metrics["RMSE"].idxmin()]

st.success(f"{metric_best_model['Model']} is the best based on metrics.")

st.write(f"""
**Performance Metrics of the best model:**

• MAE: {metric_best_model['MAE']}  
• MSE: {metric_best_model['MSE']}  
• RMSE: {metric_best_model['RMSE']}  
• R² Score: {metric_best_model['R2']}
""")

# -------------------------------------------------
# 🧠 SCENARIO-BASED RECOMMENDATION
# -------------------------------------------------

st.markdown("---")
st.subheader("🧠 Scenario-Based Recommendation")

if route_distance_km < 5 and traffic_density == "Low":
    scenario_model = "Multiple Linear Regression"
    reason = "Short distance and low traffic → linear relationships"

elif (
    traffic_density == "High"
    or "Storm" in weather_condition
    or "Fog" in weather_condition
):
    scenario_model = "Decision Tree"
    reason = "Complex conditions → non-linear patterns"

else:
    scenario_model = "Random Forest"
    reason = "Balanced conditions → ensemble model is robust"

st.success(f"{scenario_model} is recommended based on current conditions.")

st.write(f"""
**Reason:**
{reason}

**Conditions:**
• Distance: {route_distance_km} km  
• Traffic: {traffic_density}  
• Weather: {weather_condition}  
• Terrain: {terrain_type}  
• Number of stops: {number_of_stops}
""")

# -------------------------------------------------
# ⚖️ FINAL COMPARISON
# -------------------------------------------------

st.markdown("---")
st.subheader("⚖️ Recommendation Insight")

st.write(f"""
• 📊 Metric-Based Best Model: **{metric_best_model['Model']}**  
• 🧠 Scenario-Based Model: **{scenario_model}**

This shows that while one model performs best overall, different models
can be more effective depending on real-world delivery conditions.
""")
