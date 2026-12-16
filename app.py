"""
Flight Fare Estimator - Streamlit app for INSY 674 Assignment 2.

Loads the model trained in Assignment 1, takes flight details from a form,
validates them, and returns an estimated fare.

Run locally with:  streamlit run app.py
"""

import datetime
import json

import joblib
import streamlit as st

from features import build_raw_row, prepare_features, validate_flight

MODEL_PATH = "flight_fare_model.joblib"
METADATA_PATH = "model_metadata.json"

st.set_page_config(page_title="Flight Fare Estimator", page_icon="✈️")


# ---- 1. Load the saved model and metadata ---------------------------------

@st.cache_resource
def load_model():
    """Load the saved pipeline once and keep it in memory."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    """Load the values seen in training: dropdown options, date range, metrics."""
    with open(METADATA_PATH) as f:
        return json.load(f)


try:
    model = load_model()
    metadata = load_metadata()
except FileNotFoundError as error:
    st.error(f"Missing file: {error.filename}. Run 'python train_model.py' to create it.")
    st.stop()
except Exception as error:
    st.error(f"The model could not be loaded: {error}. Check the package versions in requirements.txt.")
    st.stop()


# ---- 2. Sidebar: model information ------------------------------------------

metrics = metadata["metrics"]
with st.sidebar:
    st.header("About the model")
    st.write("Gradient Boosting model trained on domestic flights in India, March to June 2019 (Kaggle).")
    st.metric("Average error on unseen flights (MAE)", f"₹{metrics['MAE']:,.0f}")
    st.metric("R²", f"{metrics['R2']:.2f}")
    st.caption(f"A baseline that always predicts the average fare is off by ₹{metrics['baseline_MAE']:,.0f}.")
    st.write("**Limits:** fares are from 2019, the data has no booking date, "
             "and it covers five routes, economy and premium economy only.")


# ---- 3. Input form -------------------------------------------------------------

st.title("✈️ Flight Fare Estimator")
st.write("Enter the flight details from a booking screen to get an estimated ticket price.")

with st.form("flight_form"):
    col1, col2 = st.columns(2)
    with col1:
        airline = st.selectbox("Airline", metadata["airlines"], index=metadata["airlines"].index("IndiGo"))
        source = st.selectbox("From", metadata["sources"], index=metadata["sources"].index("Banglore"))
        destination = st.selectbox("To", metadata["destinations"], index=metadata["destinations"].index("Delhi"))
        journey_date = st.date_input("Date of journey", value=datetime.date(2019, 5, 15))
    with col2:
        dep_time = st.time_input("Departure time", value=datetime.time(6, 20))
        arrival_time = st.time_input("Arrival time", value=datetime.time(9, 10))
        total_stops = st.selectbox("Stops", metadata["stops"])
        additional_info = st.selectbox("Fare conditions", metadata["additional_info"])

    col3, col4 = st.columns(2)
    hours = col3.number_input("Duration (hours)", min_value=0, max_value=47, value=2)
    minutes = col4.number_input("Duration (minutes)", min_value=0, max_value=59, value=50)

    submitted = st.form_submit_button("Estimate fare", type="primary")


# ---- 4. Validate, predict, show the result ------------------------------------

if submitted:
    # put the inputs in the same format as the training data
    raw_df = build_raw_row(airline, journey_date, source, destination, dep_time, arrival_time,
                           int(hours) * 60 + int(minutes), total_stops, additional_info)

    errors, warnings = validate_flight(raw_df.iloc[0].to_dict(), metadata)

    if errors:
        st.error("This flight cannot be priced:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        try:
            fare = float(model.predict(prepare_features(raw_df))[0])
        except Exception as error:
            st.error(f"The prediction failed: {error}")
        else:
            mae = metrics["MAE"]
            st.success(f"Estimated fare: ₹{fare:,.0f}")
            st.write(f"Likely range: ₹{max(fare - mae, 0):,.0f} to ₹{fare + mae:,.0f} "
                     f"(based on the model's average error of ₹{mae:,.0f}).")
            for warning in warnings:
                st.warning(warning)
