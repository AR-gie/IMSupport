# Seasonal Naive notebook explanation

Notebook: [`02_seasonal_naive.ipynb`](../notebooks/02_seasonal_naive.ipynb)

## What this model does

Seasonal Naive predicts each period by copying the value one full seasonal cycle
earlier. For a forecast longer than one cycle, it uses its own earlier forecast
values to extend that repeating pattern.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Lines 1–5:** Declare the function and its three inputs: training series,
  forecast dates, and aggregation frequency.
- **Lines 6–12:** Select the seasonal cycle length: 7 daily periods, 52 weekly,
  12 monthly, 4 quarterly, or 1 yearly.
- **Line 13:** Copy training values to a mutable list, preserving the original
  series.
- **Line 14:** Create an empty list for predictions.
- **Line 15:** Iterate once for each forecast date.
- **Line 16:** Copy the value exactly one cycle behind the current position.
- **Line 17:** Append that prediction to history. This allows the method to repeat
  its seasonal pattern over longer forecast horizons without reading test actuals.
- **Line 18:** Return all predictions as a numeric NumPy array.

## Package roles in this model

This model is implemented directly rather than imported from a forecasting
library. pandas supplies the training Series and its numeric conversion;
`tolist()` makes a mutable history so each generated prediction can be appended.
NumPy's `asarray` converts the final list back to the consistent array format
expected by the shared evaluator.

For the common data preparation and evaluation cells, see
[Shared notebook workflow](shared_workflow.md).

## Limitations

Seasonal Naive assumes the selected cycle repeats. The 52-week seasonal period is
weakly supported by only about two years of source data; yearly has only two total
periods, leaving one for training and one for testing at 70/30. See
[Questions and glossary](questions_and_glossary.md) for frequency and minimum-history
details.

