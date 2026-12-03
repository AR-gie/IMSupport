# Croston SBA notebook explanation

Notebook: [`07_croston_sba.ipynb`](../notebooks/07_croston_sba.ipynb)

## What this model does

Croston SBA is designed for intermittent demand: it separately smooths positive
demand sizes and the intervals between positive events, then estimates a demand
rate. It returns a constant rate for every test period.

The evaluation runs this model separately on daily, weekly, monthly, and quarterly data. Daily, weekly, and monthly use chronological 70/30 splits; quarterly uses seven training periods and one test period. The notebook separates each frequency's prediction table, metrics, and individual diagnostic graphs. Quarterly remains visibly flagged as limited.

## Model code cell 7 — line-by-line

- **Line 1:** Define the function with training values, requested dates, and
  frequency.
- **Line 2:** Mark frequency unused; the same calculation applies to every
  aggregation level.
- **Line 3:** Convert training demand to a numeric array.
- **Line 4:** Find positions where demand is positive.
- **Lines 5–6:** If there has never been positive demand, return zero for every
  requested date.
- **Line 8:** Set the smoothing factor `alpha` to 0.1.
- **Lines 9–11:** Initialize smoothed demand size from the first positive event
  and smoothed interval from its position; start the event interval counter.
- **Line 12:** Initialize a list of predictions.
- **Line 13:** Process values after the first positive event.
- **Lines 14–17:** At a positive event, update smoothed size and interval and
  restart the interval count.
- **Lines 18–19:** At a zero-demand period, increase the interval counter.
- **Line 20:** Calculate the SBA-adjusted rate:
  `(1 - alpha / 2) * smoothed_size / smoothed_interval`, floored at zero.
- **Line 21:** Repeat that rate for the full test block.

Croston SBA is implemented in the notebook rather than provided by a third-party
forecasting package. pandas supplies the training Series; NumPy finds positive
periods, stores the demand array, and repeats the final rate across the requested
test dates. This function sees one training block and returns one fixed-rate
forecast path.

The model only sees training periods. The common workflow guide explains how
predictions are aligned, evaluated, and saved.

## Interpretation and caveat

The output is a rate per period, not an event date or a prediction of which
period will contain a sale. Because missing dates in this dataset are zero-filled,
the number and spacing of zero values strongly affect the estimated interval.
Validate the underlying no-records-equals-zero assumption before interpreting
this model operationally.

