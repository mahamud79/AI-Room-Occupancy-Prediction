
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "Final_Soft_Voting_Model.joblib"
METADATA_PATH = BASE_DIR / "Model_Metadata.json"

st.set_page_config(
    page_title="AI Room Occupancy Prediction",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()

FEATURES = metadata["feature_names"]
CLASS_NAMES = metadata["class_names"]
CLASS_IDS = metadata["classes"]

CLASS_MAP = {
    int(class_id): name
    for class_id, name in zip(CLASS_IDS, CLASS_NAMES)
}

MODEL_CLASSES = [
    int(c) for c in model.named_steps["classifier"].classes_
]

# ==========================================
# 3. INITIALIZE SESSION HISTORY
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

# ==========================================
# 4. DEFAULT SENSOR VALUES
# ==========================================

DEFAULTS = {
    "S1_Temp": 25.38,
    "S2_Temp": 25.38,
    "S3_Temp": 24.94,
    "S4_Temp": 25.75,
    "S1_Light": 0,
    "S2_Light": 0,
    "S3_Light": 0,
    "S4_Light": 0,
    "S1_Sound": 0.08,
    "S2_Sound": 0.05,
    "S3_Sound": 0.06,
    "S4_Sound": 0.08,
    "S5_CO2": 360,
    "S5_CO2_Slope": 0,
    "S6_PIR": 0,
    "S7_PIR": 0
}

# ==========================================
# 5. DASHBOARD HEADER
# ==========================================

st.title("🏠 AI Room Occupancy Prediction")

st.write(
    "Enter environmental sensor readings "
    "to predict the number of people inside the room."
)

st.caption(
    "Powered by Soft Voting Ensemble Machine Learning"
)

st.divider()

# ==========================================
# 6. SENSOR INPUT SECTION
# ==========================================

st.subheader("📡 Environmental Sensor Readings")

sensor_values = {}

columns = st.columns(2)

for index, feature in enumerate(FEATURES):

    with columns[index % 2]:

        sensor_values[feature] = st.number_input(
            feature,
            value=float(DEFAULTS.get(feature, 0)),
            format="%.6f",
            key=f"sensor_{feature}"
        )

st.divider()

# ==========================================
# 7. PREDICTION SECTION
# ==========================================

if st.button(
    "🔍 PREDICT OCCUPANCY",
    use_container_width=True
):

    try:

        # Prepare raw sensor data
        input_data = pd.DataFrame(
            [[sensor_values[f] for f in FEATURES]],
            columns=FEATURES
        )

        # Predict occupancy
        prediction = int(
            model.predict(input_data)[0]
        )

        # Calculate probabilities
        probabilities = model.predict_proba(
            input_data
        )[0]

        # Find predicted class name
        predicted_name = CLASS_MAP[prediction]

        # Find confidence
        class_index = MODEL_CLASSES.index(prediction)

        confidence = float(
            probabilities[class_index] * 100
        )

        # ==================================
        # 8. DISPLAY PREDICTION
        # ==================================

        st.subheader("📊 Prediction Result")

        st.success(
            f"Predicted Occupancy: {predicted_name}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # Probability Table
        probability_data = pd.DataFrame({

            "Occupancy Class": [
                CLASS_MAP[int(c)]
                for c in MODEL_CLASSES
            ],

            "Probability (%)": [
                float(p) * 100
                for p in probabilities
            ]

        })

        probability_data["Probability (%)"] = (
            probability_data["Probability (%)"].round(2)
        )

        st.subheader("Class Probabilities")

        st.dataframe(
            probability_data,
            use_container_width=True,
            hide_index=True
        )

        # Probability Chart
        st.bar_chart(
            probability_data.set_index("Occupancy Class")
        )

        # ==================================
        # 9. SAVE PREDICTION HISTORY
        # ==================================

        record = {

            "Timestamp": pd.Timestamp.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            **sensor_values,

            "Predicted Occupancy": predicted_name,

            "Confidence (%)": round(confidence, 2)

        }

        # Save individual class probabilities
        for class_id, probability in zip(
            MODEL_CLASSES,
            probabilities
        ):

            record[
                f"{CLASS_MAP[class_id]} (%)"
            ] = round(float(probability) * 100, 2)

        st.session_state["prediction_history"].append(
            record
        )

        st.success(
            "Prediction Completed Successfully!"
        )

    except Exception as error:

        st.error(
            f"Prediction Error: {error}"
        )

# ==========================================
# 10. PREDICTION HISTORY DASHBOARD
# ==========================================

if st.session_state["prediction_history"]:

    st.divider()

    st.subheader("📜 Prediction History")

    history_df = pd.DataFrame(
        st.session_state["prediction_history"]
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Download CSV
    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="📥 Download Prediction History (CSV)",

        data=csv_data,

        file_name="Room_Occupancy_History.csv",

        mime="text/csv"

    )

    # Clear History
    if st.button("🗑️ Clear Prediction History"):

        st.session_state["prediction_history"] = []

        st.rerun()

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Room Occupancy Prediction | "
    "Soft Voting Ensemble | 16 Sensor Features"
)
