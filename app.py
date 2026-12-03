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
    "MAE": [4.8, 2.9, 3.5],
    "MSE": [30.2, 12.1, 18.3],
    "RMSE": [5.49, 3.48, 4.27],
    "R2": [0.72, 0.89, 0.83]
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

st.caption(
    "Latitude and longitude are generated automatically using a randomly selected "
    "coordinate record from the training dataset with a similar route distance."
)

# -------------------------------------------------
# PREDICT BUTTON
# -------------------------------------------------

predict = st.button("🚀 Predict Delivery Time")

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

if predict:

    # Select a plausible coordinate example based on route distance.
    # These are simulated reference coordinates, not live GPS locations.
    selected_coordinates = choose_simulated_coordinates(
        route_distance_km,
        coordinate_reference
    )

    input_df = pd.DataFrame({
        "vegetable_type": [vegetable_type],
        "shelf_life_days": [shelf_life_days],
        "time_of_day": [time_of_day],
        "origin_latitude": [selected_coordinates["origin_latitude"]],
        "origin_longitude": [selected_coordinates["origin_longitude"]],
        "destination_latitude": [selected_coordinates["destination_latitude"]],
        "destination_longitude": [selected_coordinates["destination_longitude"]],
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
            "The coordinate pair was sampled from a training-dataset record selected "
            "from the 25 records closest to your entered route distance. It is not an "
            "actual pickup/delivery location and should be treated as a simulation."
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
