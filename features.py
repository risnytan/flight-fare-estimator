"""
Feature engineering and input validation for the flight fare model.

Used by train_model.py (to train), app.py (to serve predictions) and
test_app.py (to test). prepare_features() is copied unchanged from
Assignment 1, so a flight entered in the app is processed exactly the
same way as the training data.
"""

import pandas as pd

# The raw columns the model expects, in the format of the original Excel file.
RAW_COLUMNS = ["Airline", "Date_of_Journey", "Source", "Destination",
               "Dep_Time", "Arrival_Time", "Duration", "Total_Stops", "Additional_Info"]

STOPS_MAP = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}
MAIN_INFO = ["No info", "In-flight meal not included", "No check-in baggage included"]

MIN_DURATION_MIN = 30        # shortest plausible flight
MAX_DURATION_MIN = 2880      # 48 hours


def duration_to_minutes(text):
    """Convert a duration string such as '2h 50m' into minutes (170)."""
    hours = 0
    minutes = 0
    for part in str(text).split():
        if part.endswith("h"):
            hours = int(part[:-1])
        elif part.endswith("m"):
            minutes = int(part[:-1])
    return hours * 60 + minutes


def minutes_to_duration(total_minutes):
    """Convert minutes back into the '2h 50m' text format the model was trained on."""
    hours = int(total_minutes) // 60
    minutes = int(total_minutes) % 60
    if hours and minutes:
        return f"{hours}h {minutes}m"
    if hours:
        return f"{hours}h"
    return f"{minutes}m"


def prepare_features(df):
    """Turn raw flight rows into the features the model uses (same as Assignment 1)."""
    out = pd.DataFrame(index=df.index)

    out["Airline"] = df["Airline"]
    out["Source"] = df["Source"]
    out["Destination"] = df["Destination"]
    out["Additional_Info"] = df["Additional_Info"].where(df["Additional_Info"].isin(MAIN_INFO), "Other")

    journey = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
    out["Journey_Day"] = journey.dt.day
    out["Journey_Month"] = journey.dt.month
    out["Journey_Weekday"] = journey.dt.dayofweek

    out["Dep_Hour"] = df["Dep_Time"].str[:2].astype(int)
    out["Arr_Hour"] = df["Arrival_Time"].str[:2].astype(int)

    out["Duration_Min"] = df["Duration"].apply(duration_to_minutes)
    out["Stops"] = df["Total_Stops"].map(STOPS_MAP)

    return out


def build_raw_row(airline, journey_date, source, destination,
                  dep_time, arrival_time, duration_minutes, total_stops, additional_info):
    """Put the form inputs into a one-row DataFrame in the raw file format."""
    row = {
        "Airline": airline,
        "Date_of_Journey": journey_date.strftime("%d/%m/%Y"),
        "Source": source,
        "Destination": destination,
        "Dep_Time": dep_time.strftime("%H:%M"),
        "Arrival_Time": arrival_time.strftime("%H:%M"),
        "Duration": minutes_to_duration(duration_minutes),
        "Total_Stops": total_stops,
        "Additional_Info": additional_info,
    }
    return pd.DataFrame([row])


def validate_flight(row, metadata):
    """Check one flight before it reaches the model.

    row is a dict in the raw column format; metadata holds the values seen in
    training (saved by train_model.py).

    Returns (errors, warnings). Errors stop the prediction. Warnings let it run
    but tell the user the estimate is less reliable.
    """
    errors = []
    warnings = []

    # every field must be filled in
    for column in RAW_COLUMNS:
        if str(row.get(column, "")).strip() in ("", "None", "nan"):
            errors.append(f"{column} is missing.")
    if errors:
        return errors, warnings

    # categories must be ones the model has seen
    if row["Airline"] not in metadata["airlines"]:
        errors.append(f"Unknown airline: {row['Airline']}.")
    if row["Source"] not in metadata["sources"]:
        errors.append(f"Unknown origin: {row['Source']}.")
    if row["Destination"] not in metadata["destinations"]:
        errors.append(f"Unknown destination: {row['Destination']}.")
    if row["Total_Stops"] not in STOPS_MAP:
        errors.append(f"Stops must be one of: {', '.join(STOPS_MAP)}.")
    if row["Source"] == row["Destination"]:
        errors.append("Origin and destination cannot be the same city.")

    # date and times must be in the right format
    try:
        journey = pd.to_datetime(row["Date_of_Journey"], format="%d/%m/%Y")
    except (ValueError, TypeError):
        journey = None
        errors.append("Date must be in the format dd/mm/yyyy, for example 15/05/2019.")
    for column in ["Dep_Time", "Arrival_Time"]:
        hour = str(row[column])[:2]
        if not hour.isdigit() or int(hour) > 23:
            errors.append(f"{column} must be a time like 06:20.")

    # duration must be a realistic length
    minutes = duration_to_minutes(row["Duration"])
    if minutes < MIN_DURATION_MIN:
        errors.append(f"Duration must be at least {MIN_DURATION_MIN} minutes.")
    elif minutes > MAX_DURATION_MIN:
        errors.append("Duration cannot be more than 48 hours.")

    if errors:
        return errors, warnings

    # the model only knows March to June 2019
    first, last = pd.to_datetime(metadata["date_range"][0]), pd.to_datetime(metadata["date_range"][1])
    if not (first <= journey <= last):
        warnings.append(
            f"The model only knows fares from {first.date()} to {last.date()}, "
            "so an estimate for this date is less reliable."
        )

    # the training data has only five routes
    route = f"{row['Source']} -> {row['Destination']}"
    if route not in metadata["routes"]:
        warnings.append(f"The route {route} is not in the training data, so the estimate is less reliable.")

    return errors, warnings
