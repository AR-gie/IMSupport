# Retail Forecast Horizon Lab

An isolated Flask app for comparing the copied retail forecasting models at daily, weekly, monthly, quarterly, and yearly horizons. It copies the source CSV into this folder and does not import, edit, or write outputs to the original forecasting project.

## Run locally on Windows

From PowerShell, with the current directory set to this project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. The app binds to localhost only.
Use Python 3.10 or newer.

The app resolves its data and templates relative to `app.py`.

To run a notebook, open `notebooks/` in VS Code, select the project's `.venv`
Python kernel, and run cells from top to bottom. Notebook setup searches the
project and its immediate parent workspace for the bundled data file.

## Standalone notebooks

The `notebooks` folder contains a [data exploration notebook](notebooks/data_exploration.ipynb),
a [model comparison notebook](notebooks/model_comparison.ipynb), and one self-contained
notebook per model:

- [Naive](notebooks/01_naive.ipynb)
- [Seasonal Naive](notebooks/02_seasonal_naive.ipynb)
- [ARIMA](notebooks/03_arima.ipynb)
- [SARIMA](notebooks/04_sarima.ipynb)
- [Prophet](notebooks/05_prophet.ipynb)
- [Random Forest](notebooks/06_random_forest.ipynb)
- [Croston SBA](notebooks/07_croston_sba.ipynb)
- [Weekly Profile](notebooks/08_weekly_profile.ipynb)

Each model notebook and the model comparison notebook automatically evaluates daily,
weekly, monthly, and quarterly data. Daily, weekly, and monthly use separate
chronological 70% train / 30% test splits; quarterly uses the final quarter as its
single test point and trains on the preceding seven quarters. In the individual
model notebooks, Section 8 separates
each frequency into its own labeled subsection and output cell; Section 10 renders
holdout, history, and residual graphs as separate figures. Every test-period prediction
and its metrics are shown; test actuals are used only after forecasting. Weekly Profile
is daily-only and is marked not applicable for the other frequencies. Data exploration
does not forecast. Prediction tables, metrics, and individual frequency graph files are
written to `notebooks/outputs/`.

The notebooks use one fixed chronological holdout per evaluated frequency. They do
not use rolling test origins, walk-forward scoring, or refit a model after each test
observation. Yearly data is prepared for exploration but is not included in the model
comparisons because the source contains only two yearly periods. This notebook
workflow is separate from the Flask app, whose interactive backtest uses rolling
origins.
Quarterly training still falls below the eight-period reference minimum, and a
single test point cannot provide a stable performance estimate.

## Packages used by the notebooks and app

The package names below are the requirements-file names. Python's standard-library
modules (`base64`, `collections`, `io`, `json`, `pathlib`, `secrets`, and `warnings`)
are included with Python and do not need to be installed separately.

| Package | Role in this project |
|---|---|
| `pandas` | Reads CSV files and represents rows as DataFrames and time series as indexed Series; parses dates, groups sales into calendar frequencies, and aligns train/test periods. |
| `numpy` | Provides numeric arrays and calculations for forecast values, features, error metrics, and reproducible model inputs. |
| `matplotlib` | Builds the notebook and app charts and saves the frequency-specific PNGs. |
| `ipykernel` | Connects the project's Python environment to Jupyter notebooks in VS Code/Jupyter. |
| `statsmodels` | Fits the ARIMA and SARIMA/SARIMAX statistical models using training data. |
| `prophet` | Fits a date-based trend/seasonality model and predicts the requested dates. |
| `scikit-learn` | Supplies `RandomForestRegressor`; notebook code imports it from the `sklearn` namespace. |
| `Flask` | Serves the local browser interface in `app.py`; notebooks do not require Flask to forecast. |

The shared notebook guide explains the import lines and their roles in more detail.
The naive, seasonal-naive, Croston SBA, and Weekly Profile calculations are implemented
directly with the shared Python, pandas, and NumPy tools; they do not use a separate
forecasting package.

Line-by-line explanations, model descriptions, and a glossary/FAQ are in
[`explainations/`](explainations/README.md).

## Project documents

- [Results report](documentation/results_report.docx) - all frequency metrics and individually labeled graphs.
- [Process and model documentation](documentation/model_process_documentation.docx) - data preparation, model specifications, evaluation, and limitations.
- [Thesis draft](documentation/thesis_draft.docx) - editable academic draft with author and institution placeholders.
- [Product-level inventory implementation plan](documentation/product_level_inventory_implementation_plan.md) - proposed data requirements, SKU forecasting, replenishment calculations, testing, and decisions needed before implementation.

## What the Flask app can test

- Daily horizons: any single lead from 1 to 60 days, or a sweep of leads 1 through 60.
- Weekly horizons: any single lead from 1 to 12 weeks, or a sweep of leads 1 through 12.
- Monthly horizons: any single lead from 1 to 24 months, or a sweep of leads 1 through 24.
- Quarterly horizons: any single lead from 1 to 8 quarters, or a sweep of leads 1 through 8.
- Yearly horizons: any single lead from 1 to 10 years, or a sweep of leads 1 through 10.
- Rolling-origin backtests: models forecast the selected horizon from multiple historical cutoffs. The forecast path is fixed at each cutoff; actuals inside that horizon are not revealed to the model.
- A lead sweep forecasts the maximum supported horizon at each selected origin and reports scores for every lead using those same origins. This keeps lead-to-lead comparisons on a common test set; the maximum horizon determines how many origins have enough future actuals.
- Leakage-safe auto-selection: the first half of the origins are used to learn which model had the lowest WAPE; later origins evaluate that choice. At each origin, the selector only uses prior forecasts whose target actuals are already known. The selected model can change by origin.
- Results include aggregate MAE, RMSE, WAPE, WAPE-based accuracy, MAPE, MAPE-based accuracy, lead-by-lead scores, the latest test-origin chart, and CSV downloads.
- CSV upload is optional. Uploaded data needs `date` and `units_sold` columns.

## Data assumptions

For this project, dates with no records are treated as zero sales, as requested. This is explicit in the UI because the source data does not prove that every missing date was a true zero-sales day. Invalid dates and missing `units_sold` rows are excluded; negative units are excluded; exact duplicate source rows are removed.

The copied source has 1,000 rows. After excluding one row with a missing or invalid `units_sold`, 999 rows across 545 recorded dates remain, spanning a 727-day daily calendar. The app therefore fills absent calendar dates with zero in daily mode. Monthly mode sums records by month and fills any absent month with zero.
Weekly mode aggregates complete Monday-to-Sunday weeks, fills missing full weeks with zero, and excludes incomplete first or last weeks so partial weeks do not distort the test.

## Flask app models and test design

The app's copied model set is Naive, Seasonal Naive, ARIMA(1,1,1), SARIMA(1,1,1) with 7-day, 52-week, 12-month, or 4-quarter seasonality where applicable, Prophet, and a lag-feature Random Forest. In the Flask app, Prophet uses a fixed random seed and LBFGS optimization so rolling-origin folds are reproducible and avoid the intermittent Newton-optimizer failures observed in weekly testing. The new alternatives are:

- **Croston SBA:** an intermittent-demand baseline that smooths positive demand size and the interval between non-zero periods. Included for all supported frequencies.
- **Weekly Profile (daily only):** forecasts each upcoming week's remaining total using the mean of the last four complete training weeks, then allocates it across future days using historical weekday weights.

Daily Random Forest features include recent lags and weekday position; monthly and lower-frequency features include recent lags and calendar position. These implementations are adapted for the selected frequency and horizon, and remain local to this folder.
Daily backtests require 56 initial observations; weekly require 52 complete weeks; monthly require 16 months; quarterly require 8 quarters; yearly require 4 years. The UI samples up to 60 expanding-window origins, with five by default. Auto-selection requires at least four origins, leaving at least two for selection and later origins for holdout evaluation. Metrics pool each successful forecast point across origins. WAPE-based accuracy is `1 - WAPE`; MAPE-based accuracy is `1 - MAPE`, excluding zero-actual periods. These complements are not hit rates or probabilities. Model fit failures are shown in the results instead of silently dropped.

The supplied CSV completed default five-origin tests at the maximum horizons with no model failures: 30 days, 4 weeks, and 4 months. Across the tested models, WAPE ranged from 81.7% to 104.0% for the 30-day horizon, 35.7% to 66.9% for four weeks, and 6.9% to 34.9% for four months. Croston SBA and Weekly Profile were also high-error daily candidates (81.7% and 82.8% WAPE). This suggests the current daily series is difficult to forecast under the selected zero-fill assumption; weekly and monthly aggregation scored lower in this limited test. These five origins are exploratory evidence, not proof of production readiness. Weekly 52-period seasonality is especially weakly supported by only about two years of source data.

The source covers only two years and daily gaps are assumed zero, so results are exploratory. Use longer, verified data and business-cost metrics before operational use.
