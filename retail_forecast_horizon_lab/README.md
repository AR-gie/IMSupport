# Retail Forecast Horizon Lab

An isolated Flask app for comparing the copied retail forecasting models at daily, weekly, monthly, quarterly, and yearly horizons. It copies the source CSV into this folder and does not import, edit, or write outputs to the original forecasting project.

## Run locally on Windows

From PowerShell:

```powershell
cd C:\Users\cuadr\jupyter\notebooks\retail_forecast_horizon_lab
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. The app binds to localhost only.
Use Python 3.10 or newer.

## What can be tested

- Daily horizons: any single lead from 1 to 60 days, or a sweep of leads 1 through 60.
- Weekly horizons: any single lead from 1 to 12 weeks, or a sweep of leads 1 through 12.
- Monthly horizons: any single lead from 1 to 24 months, or a sweep of leads 1 through 24.
- Quarterly horizons: any single lead from 1 to 8 quarters, or a sweep of leads 1 through 8.
- Yearly horizons: any single lead from 1 to 10 years, or a sweep of leads 1 through 10.
- Rolling-origin backtests: models forecast the selected horizon from multiple historical cutoffs. The forecast path is fixed at each cutoff; actuals inside that horizon are not revealed to the model.
- Leakage-safe auto-selection: the first half of the origins are used to learn which model had the lowest WAPE; later origins evaluate that choice. At each origin, the selector only uses prior forecasts whose target actuals are already known. The selected model can change by origin.
- Results include aggregate MAE, RMSE, WAPE, WAPE-based accuracy, MAPE, MAPE-based accuracy, lead-by-lead scores, the latest test-origin chart, and CSV downloads.
- CSV upload is optional. Uploaded data needs `date` and `units_sold` columns.

## Data assumptions

For this project, dates with no records are treated as zero sales, as requested. This is explicit in the UI because the source data does not prove that every missing date was a true zero-sales day. Invalid dates and missing `units_sold` rows are excluded; negative units are excluded; exact duplicate source rows are removed.

The copied source has 1,000 rows, 546 recorded dates, and a 727-day calendar span. The app therefore fills absent calendar dates with zero in daily mode. Monthly mode sums records by month and fills any absent month with zero.
Weekly mode aggregates complete Monday-to-Sunday weeks, fills missing full weeks with zero, and excludes incomplete first or last weeks so partial weeks do not distort the test.

## Models and test design

The copied model set is Naive, Seasonal Naive, ARIMA(1,1,1), SARIMA(1,1,1) with a 7-day, 52-week, or 12-month seasonal period, Prophet, and a lag-feature Random Forest. Prophet uses a fixed random seed and LBFGS optimization so rolling folds are reproducible and avoid the intermittent Newton-optimizer failures observed in weekly testing. The new alternatives are:

- **Croston SBA:** an intermittent-demand baseline that smooths positive demand size and the interval between non-zero periods. Included for all supported frequencies.
- **Weekly Profile (daily only):** forecasts each upcoming week's remaining total using the mean of the last four complete training weeks, then allocates it across future days using historical weekday weights.

Daily Random Forest features include recent lags and weekday position; monthly and lower-frequency features include recent lags and calendar position. These implementations are adapted for the selected frequency and horizon, and remain local to this folder.
Daily backtests require 56 initial observations; weekly require 52 complete weeks; monthly require 16 months; quarterly require 8 quarters; yearly require 4 years. The UI samples up to 60 expanding-window origins, with five by default. Auto-selection requires at least four origins, leaving at least two for selection and later origins for holdout evaluation. Metrics pool each successful forecast point across origins. WAPE-based accuracy is `1 - WAPE`; MAPE-based accuracy is `1 - MAPE`, excluding zero-actual periods. These complements are not hit rates or probabilities. Model fit failures are shown in the results instead of silently dropped.

The supplied CSV completed default five-origin tests at the maximum horizons with no model failures: 30 days, 4 weeks, and 4 months. Across the tested models, WAPE ranged from 81.7% to 104.0% for the 30-day horizon, 35.7% to 66.9% for four weeks, and 6.9% to 34.9% for four months. Croston SBA and Weekly Profile were also high-error daily candidates (81.7% and 82.8% WAPE). This suggests the current daily series is difficult to forecast under the selected zero-fill assumption; weekly and monthly aggregation scored lower in this limited test. These five origins are exploratory evidence, not proof of production readiness. Weekly 52-period seasonality is especially weakly supported by only about two years of source data.

The source covers only two years and daily gaps are assumed zero, so results are exploratory. Use longer, verified data and business-cost metrics before operational use.
