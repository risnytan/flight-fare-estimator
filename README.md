# Flight Fare Estimator — INSY 674 Assignment 2

Risny Tan

A Streamlit web app that serves the flight fare regression model from Assignment 1. You enter the flight details shown on a booking screen and the app returns an estimated ticket price in rupees.

**Live app:** https://flight-fare-estimator-mcgill-risny.streamlit.app/

## The model

A tuned Gradient Boosting regressor trained on domestic flights in India (March to June 2019) from the Kaggle [Flight Fare Prediction](https://www.kaggle.com/datasets/nikhilmittal/flight-fare-prediction-mh) dataset. On 2,165 June flights it never saw during training, it is off by ₹1,169 on average (MAE), with an RMSE of ₹1,559 and an R² of 0.83. A baseline that always predicts the average fare is off by ₹3,291. These match the Assignment 1 results exactly.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app: form, validation, prediction |
| `features.py` | Feature engineering (same as Assignment 1) and input validation |
| `train_model.py` | Trains the model and saves the two files below |
| `flight_fare_model.joblib` | The saved model pipeline (preprocessing + model) |
| `model_metadata.json` | Values from training: dropdown options, date range, test metrics |
| `test_app.py` | 26 tests, including edge cases and tests of the running app |
| `Data_Train.xlsx` | The dataset, only needed to re-train |
| `requirements.txt` | Dependencies |

## How to run it

Needs Python 3.11 or later.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. The trained model is already included, so there is nothing else to set up.

To re-train the model from the Excel file (optional):

```bash
python train_model.py
```

## Sample input and output

**A normal flight.** Input:

| Field | Value |
|---|---|
| Airline | IndiGo |
| From → To | Banglore → Delhi |
| Date of journey | 15/05/2019 |
| Departure / Arrival | 06:20 / 09:10 |
| Stops | non-stop |
| Fare conditions | No info |
| Duration | 2 hours 50 minutes |

Output:

```
Estimated fare: ₹4,185
Likely range: ₹3,016 to ₹5,354 (based on the model's average error of ₹1,169).
```

**Invalid input.** Setting To = Banglore (same as From):

```
This flight cannot be priced:
- Origin and destination cannot be the same city.
```

**Unusual but valid input.** Changing the date to 15/05/2026:

```
Estimated fare: ₹4,327
⚠ The model only knows fares from 2019-03-01 to 2019-06-27, so an estimate for this date is less reliable.
```

## Deployment approach

1. **Save the model.** `train_model.py` repeats the Assignment 1 steps and saves the whole pipeline (imputing, one-hot encoding, scaling and the Gradient Boosting model) as one `joblib` file. Saving the full pipeline means the app never has to rebuild the preprocessing.
2. **Share the feature code.** `features.py` holds `prepare_features()` from Assignment 1. Training and the app both use it, so a flight entered in the form is processed exactly like the training data.
3. **Serve it with Streamlit.** `app.py` loads the model once (cached in memory), shows a form, validates the input, and calls `model.predict`. A prediction takes about 10 milliseconds.
4. **Host it.** The app is deployed on Streamlit Community Cloud from a public GitHub repository (steps below).

The dropdown options come from `model_metadata.json`, which `train_model.py` writes, so the form only offers airlines and cities the model knows.

## Input validation and error handling

The form prevents most bad input: airline, cities, stops and fare conditions are dropdowns, the date is a date picker, and the duration fields only accept whole numbers in a set range. `validate_flight()` in `features.py` then checks the rest before anything reaches the model.

**Blocked, with the reason shown:** a missing field, an airline, city or stop count the model has never seen, the same city as origin and destination, a date or time in the wrong format, and a duration under 30 minutes or over 48 hours.

**Allowed, with a warning:** a date outside March–June 2019 (the model is extrapolating) and a route that is not in the training data.

**Failures handled without crashing:** a missing model file stops the app with an instruction to run `train_model.py`; a model that won't load shows a message pointing to package versions; any error during prediction is caught and shown as a message instead of a traceback.

## Testing

```bash
python test_app.py
```

26 tests: a normal flight, 9 invalid inputs, 2 unusual inputs that should warn but still price, 4 extreme values (30-minute and 48-hour flights, a midnight departure, an unseen fare condition), the form-to-model conversion, and 4 tests that run the actual app with Streamlit's test harness and check it shows the right message. All pass.

## Deploying to Streamlit Community Cloud

1. Create a **public** GitHub repository and upload all the files in this folder.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, then choose to deploy from a GitHub repository.
4. Pick your repository, branch `main`, and main file `app.py`.
5. Under **Advanced settings**, choose Python 3.12.
6. Click **Deploy** and wait a few minutes for the packages to install.
7. Copy the app's URL into the top of this README.

No passwords or secret settings are needed.

## Notes and limitations

`scikit-learn` is pinned to 1.9.1, the version the model was saved with, because a `joblib` file can fail to load under a different version. The other packages use minimum versions.

The model's limits carry over from Assignment 1: the fares are from 2019 (before COVID), the data has no booking date, so the model can't account for how early a ticket was bought, and it covers five routes in India, economy and premium economy only. The app lists these in the sidebar.
