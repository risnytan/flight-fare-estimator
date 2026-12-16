"""
Edge case tests for the flight fare app.

Checks that invalid input is rejected before reaching the model, that unusual
but valid input still gets a price (with a warning), that extreme values
don't crash the model, and that the running app shows the right message.

Run with:  python test_app.py
"""

import datetime
import json

import joblib
import pandas as pd

from features import build_raw_row, duration_to_minutes, prepare_features, validate_flight

model = joblib.load("flight_fare_model.joblib")
with open("model_metadata.json") as f:
    metadata = json.load(f)

results = []


def check(description, condition):
    """Print one test result and remember it."""
    results.append(condition)
    print(("  PASS  " if condition else "  FAIL  ") + description)


def make_flight(**changes):
    """A valid flight, with any field changed for a test."""
    flight = {"Airline": "IndiGo", "Date_of_Journey": "15/05/2019", "Source": "Banglore",
              "Destination": "Delhi", "Dep_Time": "06:20", "Arrival_Time": "09:10",
              "Duration": "2h 50m", "Total_Stops": "non-stop", "Additional_Info": "No info"}
    flight.update(changes)
    return flight


def predict(flight):
    return model.predict(prepare_features(pd.DataFrame([flight])))[0]


print("\n1. A normal flight is accepted and priced")
errors, warnings = validate_flight(make_flight(), metadata)
check("no errors and no warnings", errors == [] and warnings == [])
price = predict(make_flight())
check(f"price is realistic (₹{price:,.0f})", 1000 < price < 60000)

print("\n2. Invalid input is rejected")
invalid = [
    ("unknown airline", make_flight(Airline="Air Canada")),
    ("unknown city", make_flight(Source="Montreal")),
    ("origin same as destination", make_flight(Destination="Banglore")),
    ("invalid number of stops", make_flight(Total_Stops="7 stops")),
    ("wrong date format", make_flight(Date_of_Journey="2019-05-15")),
    ("hour above 23", make_flight(Dep_Time="25:00")),
    ("duration of zero", make_flight(Duration="0m")),
    ("duration longer than 48 hours", make_flight(Duration="50h")),
    ("missing airline", make_flight(Airline="")),
]
for description, flight in invalid:
    errors, _ = validate_flight(flight, metadata)
    check(description, len(errors) > 0)

print("\n3. Unusual but valid input gets a price and a warning")
unusual = [
    ("date in 2026, outside the training data", make_flight(Date_of_Journey="15/05/2026")),
    ("route not in the training data", make_flight(Source="Delhi", Destination="Hyderabad")),
]
for description, flight in unusual:
    errors, warnings = validate_flight(flight, metadata)
    check(f"{description}: warning, no error", errors == [] and len(warnings) > 0)
    check(f"{description}: still priced (₹{predict(flight):,.0f})", predict(flight) > 0)

print("\n4. Extreme values don't crash the model")
extremes = [
    ("shortest allowed flight (30 min)", make_flight(Duration="30m")),
    ("longest allowed flight (47h 59m)", make_flight(Duration="47h 59m", Total_Stops="4 stops")),
    ("midnight departure", make_flight(Dep_Time="00:00")),
    ("fare condition not seen in training", make_flight(Additional_Info="Red-eye flight")),
]
for description, flight in extremes:
    errors, _ = validate_flight(flight, metadata)
    check(f"{description}: priced at ₹{predict(flight):,.0f}", errors == [] and predict(flight) > 0)

print("\n5. Form inputs are converted to the training format")
row = build_raw_row("IndiGo", datetime.date(2019, 5, 15), "Banglore", "Delhi",
                    datetime.time(6, 20), datetime.time(9, 10), 170, "non-stop", "No info")
check("date becomes 15/05/2019", row["Date_of_Journey"].iloc[0] == "15/05/2019")
check("170 minutes becomes '2h 50m'", row["Duration"].iloc[0] == "2h 50m")
check("'2h 50m' reads back as 170 minutes", duration_to_minutes("2h 50m") == 170)

print("\n6. The running app handles each case (Streamlit's test harness)")
import logging
from streamlit.testing.v1 import AppTest

logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").disabled = True   # hide a harmless test-mode notice


def run_app(date=None, destination=None, hours=None, minutes=None):
    """Run app.py headlessly, fill in the form, and press Estimate fare."""
    at = AppTest.from_file("app.py", default_timeout=60).run()
    if date:
        at.date_input[0].set_value(date)
    if destination:
        at.selectbox[2].set_value(destination)
    if hours is not None:
        at.number_input[0].set_value(hours)
    if minutes is not None:
        at.number_input[1].set_value(minutes)
    at.button[0].click().run()
    return at


at = run_app()
check("default flight shows a price", len(at.success) == 1 and len(at.exception) == 0)
at = run_app(date=datetime.date(2026, 5, 15))
check("2026 date shows a price and a warning", len(at.success) == 1 and len(at.warning) == 1)
at = run_app(destination="Banglore")
check("same city shows an error and no price", len(at.error) == 1 and len(at.success) == 0)
at = run_app(hours=0, minutes=0)
check("zero duration shows an error and no price", len(at.error) == 1 and len(at.success) == 0)

print(f"\n{sum(results)} of {len(results)} tests passed")
if not all(results):
    raise SystemExit(1)
