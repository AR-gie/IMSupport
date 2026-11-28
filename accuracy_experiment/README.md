# Isolated Accuracy Experiment

This folder is an isolated forecasting experiment. It does not edit or overwrite the existing six-model notebooks or their `outputs/` files.

## Purpose

The experiment tests:

- a training-fitted 99th-percentile outlier cap;
- Saturday and UK closure/holiday zero-demand guardrails;
- open-day MAPE, where exact closed or zero-sales days are excluded;
- WAPE for the complete test series;
- weekly WAPE and weekly accuracy;
- Prophet with multiplicative weekly seasonality and UK holiday support;
- Extra Trees with lag, rolling, calendar, closure, and relative-level features;
- a constrained average ensemble of SARIMA, Prophet, and Extra Trees.

## Methods

- Reproducible seed: 42
- Chronological split: 70% training, 30% test
- Outlier cap: fitted only on training data
- Closed-day rule: Saturday or the explicit UK closure list
- MAPE: open days only
- WAPE: all test days
- Weekly forecast view: calendar-week totals ending Sunday

## Isolation

The experiment uses a local copy of `Online Retail.xlsx` and writes only to `accuracy_experiment/outputs/`. It does not modify:

- the existing notebooks;
- the original report;
- the original `outputs/` folder.

## Run

From this folder:

```powers
python experiment.py
python run_more_experiments.py
python clean_split_experiments.py
python clean_walk_forward.py
python sku_data_experiments.py
```

Generated artifacts:

- `outputs/benchmark.csv`
- `outputs/forecasts.csv`
- `outputs/weekly_metrics.csv`
- `outputs/forecast_comparison.png`
- `outputs/summary.json`
- `outputs/clean_split_results.csv`
- `outputs/clean_split_forecasts.csv`
- `outputs/clean_walk_forward_summary.csv`
- `outputs/clean_walk_forward_origins.csv`
- `outputs/clean_walk_forward_forecasts.csv`
- `sku_experiment_outputs/data_correction_summary.csv`
- `sku_experiment_outputs/matched_quick_cancellations.csv`
- `sku_experiment_outputs/sku_model_results.csv`
- `sku_experiment_outputs/sku_model_forecasts.csv`

The `clean_*.py` scripts are the preferred evaluation path. They score against original uncapped test actuals and avoid using future test values as model features. Earlier outputs from `experiment.py` and `run_more_experiments.py` are retained for audit/history only and are not the clean headline benchmark.

The split comparison is not a contest between ratios: each ratio evaluates a different time period and forecast length. Use the fixed-horizon expanding walk-forward results for model comparison.

## Interpretation

WAPE remains the primary all-day benchmark because MAPE is unstable on zero-demand days. Open-day MAPE is reported separately to show performance on days with actual demand. Weekly metrics support operational planning but should not replace daily validation.
