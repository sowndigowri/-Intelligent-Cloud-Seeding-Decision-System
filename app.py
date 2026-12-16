
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from PIL import Image
from pathlib import Path



# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cloud Seeding Decision Support System",
    page_icon="🌧️",
    layout="wide"
)

st.title("Intelligent Cloud Seeding Decision Support System")

st.write(
    "A prototype system for rainfall occurrence "
    "and intensity prediction using weather data."
)

st.warning(
    "Prototype only. Predictions are not operational "
    "weather forecasts or cloud-seeding recommendations."
)


# --------------------------------------------------
# 2. MODEL PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"



# --------------------------------------------------
# 3. LOAD SAVED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    rainfall_model = joblib.load(
        MODEL_DIR / "enhanced_rainfall_random_forest.pkl"
    )

    enhanced_features = joblib.load(
        MODEL_DIR / "enhanced_weather_features.pkl"
    )

    rain_classifier = joblib.load(
        MODEL_DIR / "rain_occurrence_classifier.pkl"
    )

    rain_threshold = joblib.load(
        MODEL_DIR / "rain_threshold.pkl"
    )

    return (
        rainfall_model,
        enhanced_features,
        rain_classifier,
        rain_threshold
    )


# --------------------------------------------------
# 4. LOAD DATASET-RELATIVE INTENSITY THRESHOLDS
# --------------------------------------------------

@st.cache_data
def load_intensity_thresholds():

    thresholds = joblib.load(
        MODEL_DIR / "rain_intensity_thresholds.pkl"
    )

    low_limit = float(thresholds["low"])
    moderate_limit = float(thresholds["moderate"])

    return low_limit, moderate_limit
# --------------------------------------------------
# 5. WEATHER INPUT DEFAULT VALUES
# --------------------------------------------------

defaults = {
    "RH_2m": 76.92306,
    "TMP_2m": 300.20273,
    "VIS_2m": 24226.638,
    "GUST_10m": 7.087677,
    "hcdc_atmc": 54.752661,
    "LCDC_atmc": 5.994791,
    "MCDC_atmc": 3.658854,
    "PRMSL_msl": 100827.25,
    "PRES_sfc": 99829.02,
    "TMP_sfc": 303.4964,
    "TCDCRO_atmc": 83.49544,
    "UGRD_10m": 0.446103,
    "UGRD_50m": 0.631899,
    "VGRD_10m": 0.096337,
    "VGRD_50m": 0.125047,
    "VLCDC_atmc": 0.000010,
    "TSOIL_l4": 301.518,
    "month": 6
}


# --------------------------------------------------
# 6. WEATHER INPUT INTERFACE
# --------------------------------------------------

st.header("Weather Information")

st.write(
    "Enter the weather measurements for the "
    "location you want to analyze."
)

with st.form("weather_prediction_form"):

    col1, col2, col3 = st.columns(3)

    weather_input = {}

    input_columns = [
        col1, col2, col3
    ]

    for index, (feature, default_value) in enumerate(
        defaults.items()
    ):

        column = input_columns[index % 3]

        with column:

            weather_input[feature] = st.number_input(
                feature,
                value=float(default_value),
                format="%.6f"
            )

    st.subheader("Cloud Image")

    uploaded_image = st.file_uploader(
        "Upload a cloud image",
        type=["jpg", "jpeg", "png"]
    )

    submit_button = st.form_submit_button(
        "Predict Rainfall",
        use_container_width=True
    )


# --------------------------------------------------
# 7. PREDICTION
# --------------------------------------------------

if submit_button:

    if uploaded_image is None:

        st.error("Please upload a cloud image.")

    else:

        try:

            # Load saved models
            (
                rainfall_model,
                enhanced_features,
                rain_classifier,
                rain_threshold
            ) = load_models()

            # Load intensity limits
            low_limit, moderate_limit = (
                load_intensity_thresholds()
            )

            # Display uploaded image
            image = Image.open(
                uploaded_image
            ).convert("RGB")

            st.subheader("Uploaded Cloud Image")

            st.image(
                image,
                use_container_width=True
            )

            # Create weather dataframe
            weather_df = pd.DataFrame(
                [weather_input]
            )

            # Calculate derived features
            weather_df["Wind_Speed_10m"] = np.sqrt(
                weather_df["UGRD_10m"] ** 2
                + weather_df["VGRD_10m"] ** 2
            )

            weather_df["Wind_Speed_50m"] = np.sqrt(
                weather_df["UGRD_50m"] ** 2
                + weather_df["VGRD_50m"] ** 2
            )

            weather_df["Average_Cloud_Cover"] = (
                weather_df[
                    [
                        "LCDC_atmc",
                        "MCDC_atmc",
                        "hcdc_atmc"
                    ]
                ].mean(axis=1)
            )

            # Arrange features in saved model order
            X_input = weather_df[
                enhanced_features
            ]

            # Validate input
            if X_input.isnull().any().any():

                raise ValueError(
                    "Missing weather input values."
                )

            if not np.isfinite(
                X_input.to_numpy(dtype=float)
            ).all():

                raise ValueError(
                    "Invalid weather input values."
                )

            # Rain occurrence prediction
            rain_probability = (
                rain_classifier.predict_proba(
                    X_input
                )[0][1]
            )

            rain_prediction = (
                rain_probability >= rain_threshold
            )

            # Rainfall intensity prediction
            if rain_prediction:

                predicted_amount = float(
                    rainfall_model.predict(
                        X_input
                    )[0]
                )

                if predicted_amount <= low_limit:

                    intensity = "Low"

                elif predicted_amount <= moderate_limit:

                    intensity = "Moderate"

                else:

                    intensity = "High"

            else:

                intensity = "No Rainfall"

            # Display final results
            st.divider()

            st.header("Rainfall Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.subheader("Rainfall Occurrence")

                if rain_prediction:

                    st.success("YES")

                else:

                    st.info("NO")

            with result_col2:

                st.subheader("Rainfall Intensity")

                if rain_prediction:

                    if intensity == "Low":

                        st.info("LOW")

                    elif intensity == "Moderate":

                        st.warning("MODERATE")

                    else:

                        st.error("HIGH")

                else:

                    st.info("NO RAINFALL")

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# --------------------------------------------------
# 8. PROJECT LIMITATIONS
# --------------------------------------------------

st.divider()

st.caption(
    "Research prototype | Weather-based rainfall prediction. "
    "The uploaded cloud image is displayed but is not used "
    "by the rainfall prediction models. Intensity categories "
    "are based on the dataset's positive rainfall distribution, "
    "not verified meteorological thresholds."
)
