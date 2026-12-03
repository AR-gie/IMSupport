# Random Forest notebook explanation

Notebook: [`06_random_forest.ipynb`](../notebooks/06_random_forest.ipynb)

## What this model does

Random Forest learns a relationship between recent target lags/calendar features
and the next observed training value. It then predicts one future step at a time,
feeding each of its own predictions into the next step.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

### `_forest_features`, lines 2–19

- **Line 1:** Import `RandomForestRegressor` from scikit-learn's ensemble module.
  scikit-learn is the installed package name; `sklearn` is its Python import
  namespace. The estimator trains many decision trees and averages their
  regression predictions.
- **Line 2:** Define the feature builder for a history, target date, and frequency.
- **Line 3:** Convert history values to a numeric array.
- **Lines 4–11:** Build `lag_1`, `lag_2`, `lag_3`, a three-period mean, and sine/cosine
  encodings for month-of-year. Sine/cosine features represent a circular calendar
  without an artificial December-to-January gap.
- **Lines 12–18:** For daily data, add a seven-period lag, seven-period mean, and
  sine/cosine encoding of weekday position.
- **Line 19:** Return the feature dictionary.

### `forecast_random_forest`, lines 20–51

- **Lines 20–24:** Define the forecast function. Daily data uses seven lags;
  other frequencies use three. To create at least one supervised training example,
  the training series must be longer than the selected lag count.
- **Lines 25–27:** Select the minimum lag count and initialize training feature
  rows and target values.
- **Lines 28–33:** For each training position after the required lags, create
  features using only earlier values and pair them with the current training
  target. This builds supervised examples without looking forward.
- **Lines 35–41:** Configure 250 trees, a two-sample minimum leaf, all features,
  fixed random state 42, and parallel jobs. `random_state` controls the
  estimator's random choices so runs are repeatable; `n_jobs=-1` asks
  scikit-learn to use available CPU cores.
- **Line 42:** Fit the forest to training features and targets. pandas converts
  the feature dictionaries into the tabular input accepted by scikit-learn.
- **Lines 44–45:** Start recursive forecasting with the known training history and
  create the prediction list.
- **Line 46:** Loop over the requested dates.
- **Line 47:** Build that date's features from current history.
- **Line 48:** Predict one value and prevent a negative recursive value.
- **Lines 49–50:** Store the prediction and append it to history for the next
  forecast step.
- **Line 51:** Return all predictions as a NumPy array.

The division of package work is: pandas stores dated training values and creates
the estimator's feature tables; NumPy calculates numeric lag/calendar features
and standardizes the output array; scikit-learn trains and calls the random
forest. The model is fitted once per frequency on the training split, not once
per rolling test origin.

The exact code-cell line count includes blank lines; consult the notebook's cell
if line numbers shift after edits.

## Forecast interpretation

The model is trained once, not retrained on each test actual. It uses its own
previous predictions as lags across the test horizon. Long recursive horizons
can accumulate error; this is one reason to inspect both the forecast path and
the residual diagnostics.

