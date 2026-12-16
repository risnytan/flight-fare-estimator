"""
Train the flight fare model and save it for the web app.

This script repeats the modelling steps from Assignment 1 and writes two files:

  flight_fare_model.joblib  the full pipeline (imputing, encoding, scaling, model)
  model_metadata.json       the values seen in training, used by the app for
                            dropdown options, input validation and the metrics
                            shown in the sidebar

The hyperparameters below are the ones RandomizedSearchCV selected in
Assignment 1. They are written out here rather than searched again so this
script finishes in seconds and gives the same model every time.

Run it with:  python train_model.py
"""

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import prepare_features

DATA_PATH = "Data_Train.xlsx"
MODEL_PATH = "flight_fare_model.joblib"
METADATA_PATH = "model_metadata.json"

TEST_START = "2019-06-09"          # journeys from this date are the test set
RANDOM_STATE = 42

NUM_ATTRIBS = ["Journey_Day", "Journey_Month", "Journey_Weekday",
               "Dep_Hour", "Arr_Hour", "Duration_Min", "Stops"]
CAT_ATTRIBS = ["Airline", "Source", "Destination", "Additional_Info"]

# Chosen by RandomizedSearchCV in Assignment 1 (cross-validated MAE 1761).
BEST_PARAMS = {
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 5,
    "n_estimators": 260,
    "subsample": 0.85,
}


def clean_data(df):
    """Remove duplicates, bad rows and business class fares. Same as Assignment 1."""
    df = df.drop_duplicates()
    df = df.dropna()
    df = df[df["Airline"] != "Jet Airways Business"]
    df = df[df["Duration"].str.contains("h")].copy()
    df["Destination"] = df["Destination"].replace("New Delhi", "Delhi")
    df["Additional_Info"] = df["Additional_Info"].replace("No Info", "No info")
    return df


def build_pipeline():
    """Preprocessing plus the tuned Gradient Boosting model, as one pipeline."""
    num_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                 OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    preprocessing = ColumnTransformer([
        ("num", num_pipeline, NUM_ATTRIBS),
        ("cat", cat_pipeline, CAT_ATTRIBS),
    ])
    model = GradientBoostingRegressor(random_state=RANDOM_STATE, **BEST_PARAMS)
    return make_pipeline(preprocessing, model)


def main():
    print("Loading", DATA_PATH)
    raw = pd.read_excel(DATA_PATH)
    raw["Journey_Date"] = pd.to_datetime(raw["Date_of_Journey"], format="%d/%m/%Y")
    raw = raw.sort_values("Journey_Date", kind="stable").reset_index(drop=True)

    # split by date, exactly as in Assignment 1
    train_raw = clean_data(raw[raw["Journey_Date"] < TEST_START])
    test_raw = clean_data(raw[raw["Journey_Date"] >= TEST_START])
    print(f"Training flights: {len(train_raw)}   test flights: {len(test_raw)}")

    X_train, y_train = prepare_features(train_raw), train_raw["Price"]
    X_test, y_test = prepare_features(test_raw), test_raw["Price"]

    print("Training the model...")
    model = build_pipeline().fit(X_train, y_train)

    # evaluate on the held-out June flights, and on a baseline for comparison
    predictions = model.predict(X_test)
    baseline = DummyRegressor().fit(X_train, y_train).predict(X_test)
    metrics = {
        "MAE": round(float(mean_absolute_error(y_test, predictions)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 2),
        "R2": round(float(r2_score(y_test, predictions)), 3),
        "baseline_MAE": round(float(mean_absolute_error(y_test, baseline)), 2),
        "baseline_R2": round(float(r2_score(y_test, baseline)), 3),
    }
    print("Test set:", metrics)

    joblib.dump(model, MODEL_PATH)
    print("Saved", MODEL_PATH)

    # everything the app needs to build its dropdowns and validate input
    all_clean = clean_data(raw)
    durations = X_train["Duration_Min"]
    metadata = {
        "airlines": sorted(all_clean["Airline"].unique().tolist()),
        "sources": sorted(all_clean["Source"].unique().tolist()),
        "destinations": sorted(all_clean["Destination"].unique().tolist()),
        "routes": sorted((all_clean["Source"] + " -> " + all_clean["Destination"]).unique().tolist()),
        "additional_info": ["No info", "In-flight meal not included",
                            "No check-in baggage included", "Other"],
        "stops": ["non-stop", "1 stop", "2 stops", "3 stops", "4 stops"],
        "duration_range": [int(durations.min()), int(durations.max())],
        "date_range": [str(all_clean["Journey_Date"].min().date()),
                       str(all_clean["Journey_Date"].max().date())],
        "price_range": [int(all_clean["Price"].min()), int(all_clean["Price"].max())],
        "metrics": metrics,
        "training_flights": len(train_raw),
        "test_flights": len(test_raw),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print("Saved", METADATA_PATH)


if __name__ == "__main__":
    main()
