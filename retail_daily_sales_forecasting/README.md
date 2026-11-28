# Retail Daily Sales: Monthly Forecasting Study

This is a self-contained, separate project that applies the same six forecasting methods used in the Online Retail study to a local copy of `retail-daily-sales.csv`.

## Forecast target and workflow

- **Target:** monthly sum of `units_sold`, matching the provided Power BI visualization.
- **Source period:** January 2023–December 2024.
- **Granularity:** 24 consecutive months.
- **Evaluation:** chronological 70/30; 16 months initialize the models, then 8 rolling one-month-ahead forecasts.
- **Models:** Naive, Seasonal Naive, ARIMA, SARIMA, Prophet, and Random Forest.
- **Metrics:** WAPE-based accuracy (`1 - WAPE`), MAPE-based accuracy (`1 - MAPE`), WAPE, MAPE, MAE, RMSE, and R-squared.

The source contains only 1,000 records across 546 calendar dates. Missing days are therefore not assumed to be zero-sales days. We aggregate observed rows to month and verify all 24 months are represented. One row with missing `units_sold` is excluded. For each one-month-ahead test forecast, the model sees only earlier months; the current month's actual is added to history only after its forecast.

## Contents

- `retail-daily-sales.csv` — isolated copy of the input file.
- `src/retail_forecasting.py` — reusable reference implementation exercised by the Python tests.
- `notebooks/00_data_exploration.ipynb` — raw-data inspection, cleaning, monthly aggregation, split, and exploratory charts.
- `notebooks/01_naive.ipynb` through `06_random_forest.ipynb` — each repeats the full inspect → clean → explore → split → fit → evaluate → chart workflow for one model.
- `notebooks/07_model_comparison.ipynb` — rolling one-month-ahead benchmark, accuracy ranking, and forecast charts.
- `HOW_TO_RUN.md` — setup and run instructions.
- `FINDINGS.md` — measured benchmark and limitations.
- `EXPLANATION.txt` — plain-language description of the workflow.
- `outputs/` — generated CSV, JSON, and PNG results.
- `outputs/model_comparison_with_training.png` — separate comparison chart showing the full training history, test actuals, and rolling forecasts.
- `tests/test_retail_forecasting.py` — data, split, missing-month, and no-leakage checks.

The notebooks follow the section-by-section structure of the original project notebooks, while using this project's own target, cleaning rules, and leakage-safe monthly split. Each notebook has been executed and includes its rendered tables and charts.

Each notebook defines the data-preparation and scoring helpers it needs in its own cells. Individual model notebooks contain only that model's forecast function; the comparison notebook defines all six. They do not import `src/retail_forecasting.py`, so that source file can be absent without preventing a notebook from running.

## Important limitation

Only 16 months are available to initialize the forecasts, which is short for annual seasonality. The seasonal-naive and SARIMA annual cycles are weakly supported, and the eight one-month-ahead test results provide a small evaluation sample. Results are exploratory, not production guarantees. The rolling graph updates as each month's actual becomes available; it does not claim that a model can anticipate unseen shocks several months in advance.
