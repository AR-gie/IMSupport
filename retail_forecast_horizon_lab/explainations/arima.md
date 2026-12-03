# ARIMA notebook explanation

Notebook: [`03_arima.ipynb`](../notebooks/03_arima.ipynb)

## What this model does

The notebook fits a fixed ARIMA(1,1,1) model to the training series and requests a
multi-step forecast for the complete test block. The order is a benchmark choice;
the notebook does not search for a better order using test data.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import the statsmodels `ARIMA` implementation.
- **Line 2:** Define `forecast_arima`; receive train values, requested forecast
  dates, and frequency.
- **Line 3:** Mark frequency unused because this fixed ARIMA specification does
  not use a seasonal period.
- **Line 4:** Cast training values to float, construct ARIMA(1,1,1), and fit its
  parameters using training data only.
- **Line 5:** Forecast the number of dates requested and return the predictions
  as a NumPy array.

The shared runner validates length and finite values, clips negative forecasts to
zero, and scores only after predictions are complete. See
[Shared notebook workflow](shared_workflow.md).

## Reading the order

- `p=1`: one autoregressive lag.
- `d=1`: first differencing is used to represent changes rather than directly
  modeling the original level.
- `q=1`: one moving-average error term.

The order is not automatically optimal. For weak or highly seasonal daily data,
ARIMA(1,1,1) may underfit patterns. Compare it with Seasonal Naive, SARIMA, and
the other model results on the same holdout.

