# Naive notebook explanation

Notebook: [`01_naive.ipynb`](../notebooks/01_naive.ipynb)

## What this model does

The Naive forecast is a persistence baseline: every forecast period receives the
last observed value from the training partition. It does not learn a trend,
seasonality, weekday pattern, or explanatory relationship. Its simplicity makes
it useful as a benchmark for the more complex models.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Define `forecast_naive` with training values, dates to forecast, and
  frequency. The return annotation documents a numeric NumPy array.
- **Line 2:** Mark `frequency` unused; this model behaves the same at every
  aggregation level.
- **Line 3:** Read the last training value, repeat it for as many dates as were
  requested, and return the array. Only `train` and the number of forecast dates
  matter; test actual values are never supplied.

## Package roles in this model

There is no separate Naive forecasting package. The model is implemented in three
lines using the shared `pandas.Series` input and `numpy.repeat` to create the
constant forecast vector. NumPy gives the evaluation code a numeric array with
exactly one value per requested test date.

For the shared cleaning, split, evaluation, plots, and saved results, see
[Shared notebook workflow](shared_workflow.md). Metric and leakage questions are
answered in [Questions and glossary](questions_and_glossary.md).

## How to interpret it

If other models do not improve on this baseline under the same test split, their
extra complexity has not yet demonstrated value on this dataset. A high error
does not identify the cause by itself; inspect the actual/forecast and residual
plots and verify the zero-fill assumption.

