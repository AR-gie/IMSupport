# SARIMA notebook explanation

Notebook: [`04_sarima.ipynb`](../notebooks/04_sarima.ipynb)

## What this model does

SARIMA extends ARIMA with seasonal differencing and seasonal autoregressive and
moving-average terms. Its non-seasonal order is fixed at (1,1,1); the seasonal
period changes with the selected frequency.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Import `SARIMAX` from statsmodels' state-space time-series module.
  SARIMAX is the fitting/forecasting implementation used here for seasonal ARIMA;
  the notebook does not pass external regressors.
- **Line 2:** Define `forecast_sarima` with training values, requested dates, and
  frequency.
- **Lines 3–9:** Map frequency to seasonal period: daily 7, weekly 52, monthly 12,
  quarterly 4, yearly 1.
- **Lines 10–16:** Configure SARIMAX. `order=(1,1,1)` is the non-seasonal part;
  `seasonal_order=(1,1,1,period)` represents seasonal AR, differencing, MA, and
  cycle length. Disabling stationarity and invertibility enforcement lets
  estimation proceed for a broader range of short series, but does not guarantee
  a reliable fit.
- **Line 17:** Fit the model on the training series only; suppress optimizer
  progress output and cap optimization at 200 iterations.
- **Lines 18–21:** Request the full test-block forecast, extract predicted means,
  and return a NumPy array. statsmodels supplies the forecast distribution/result;
  NumPy normalizes its predicted-mean values for the shared evaluator.

pandas provides the training time series, statsmodels estimates SARIMAX, and NumPy
normalizes the returned forecast. The notebook performs this fit once per
frequency on its fixed training block; it does not roll the test origin forward.

For shared input cleaning, test split, validation, and plots, see
[Shared notebook workflow](shared_workflow.md).

## Important limitations

Seasonal differencing consumes historical observations. Weekly seasonality uses
52 periods but the source covers only about two years. Quarterly training
has seven periods versus the lab's reference minimum of eight, with only one test
period; yearly has only one
training period. The notebook warns when below that reference and may still fail
for an individual model. A visible failure is preferable to a success-shaped
fallback.

