# Prophet notebook explanation

Notebook: [`05_prophet.ipynb`](../notebooks/05_prophet.ipynb)

## What this model does

Prophet fits a trend model to training dates and units, then predicts the requested
test dates. This notebook disables yearly seasonality, enables weekly seasonality
only for daily frequency, and uses an additive seasonality mode.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import the `Prophet` model class from the `prophet` package. Prophet
  supplies the trend and seasonal forecasting model; pandas and NumPy remain
  responsible for preparing and normalizing the input/output data.
- **Line 2:** Define the local forecast function.
- **Line 3:** Convert the training series to Prophet's required `ds` (date) and
  `y` (target) columns. Test values are not included.
- **Lines 4–10:** Configure weekly seasonality only for daily data, disable daily
  and yearly seasonality, choose additive seasonality, and set
  `changepoint_prior_scale` to 0.05.
- **Lines 11–18:** Attempt the initial model fit with seed 42, LBFGS optimization,
  and 1,000 iterations.
- **Lines 19–24:** If that fit raises `RuntimeError`, prepare a retry with a lower
  changepoint prior of 0.01 and a different fixed seed (43).
- **Lines 25–32:** Fit the retry and use it if successful.
- **Lines 33–37:** If the retry also raises `RuntimeError`, raise a new error
  containing both failure messages instead of silently returning a fallback.
- **Line 38:** Create a prediction frame containing only the requested dates.
- **Line 39:** Predict `yhat` for those dates and return numeric values.

`Prophet.fit` is given only the training DataFrame (`ds` means datestamp and `y`
means observed target). The `future` DataFrame contains dates but no actual test
values. pandas builds both frames; Prophet estimates and predicts; NumPy converts
the `yhat` Series to a plain numeric array for the shared evaluator.

The common evaluation cell clips negative values, verifies the prediction shape,
and computes metrics. See [Shared notebook workflow](shared_workflow.md).

## What the retry means

The retry is a numerical-stability fallback, not a second model selected by test
accuracy. It changes the changepoint prior and seed only after a fitting
`RuntimeError`. The test targets remain unused during both fit attempts.

