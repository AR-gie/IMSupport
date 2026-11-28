# How to run the retail sales forecasting project

Run this project from its own folder. It does not modify the source CSV in the parent folder or the earlier Online Retail notebooks.

## 1. Requirements

- Python 3.10 or later (Python 3.13 was used for local validation).
- Jupyter Notebook or JupyterLab.
- Packages in `requirements.txt`.

## 2. Create and activate an environment (recommended)

In PowerShell:

```powershell
Set-Location -LiteralPath 'C:\Users\cuadr\jupyter\notebooks\retail_daily_sales_forecasting'
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow activation for your user according to your organization's policy, or call the environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Run notebooks

Start Jupyter from this project directory:

```powershell
jupyter lab
```

Run notebooks in order:

1. `notebooks/00_data_exploration.ipynb`
2. `notebooks/01_naive.ipynb`
3. `notebooks/02_seasonal_naive.ipynb`
4. `notebooks/03_arima.ipynb`
5. `notebooks/04_sarima.ipynb`
6. `notebooks/05_prophet.ipynb`
7. `notebooks/06_random_forest.ipynb`
8. `notebooks/07_model_comparison.ipynb`

Each model notebook can run independently and repeats the complete inspection, cleaning, monthly aggregation, exploratory charting, chronological split, model fit, evaluation, and forecast/error chart workflow. Its cleaning, split, metrics, and model functions are defined inside the notebook; it does not import `src/retail_forecasting.py`. The comparison notebook defines all six models and evaluates them with rolling one-month-ahead forecasts: it predicts a test month, then adds that month's actual to history for the next forecast. This makes the forecast line respond to newly observed results without using a month to predict itself.

## 4. Execute all notebooks from PowerShell

From the project directory:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\00_data_exploration.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\01_naive.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\02_seasonal_naive.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\03_arima.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\04_sarima.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\05_prophet.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\06_random_forest.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\07_model_comparison.ipynb
```

Executed notebooks keep their outputs. Generated metrics, forecast tables, and charts are written under `outputs/`.

## 5. Main result files

- `outputs/monthly_units_sold.csv` — cleaned monthly target series.
- `outputs/<model>_forecast.csv`, `*_metrics.json`, `*_forecast.png`, `*_forecast_with_training.png` — individual model results and separate full-history charts.
- `outputs/model_comparison.csv` — six-model ranking.
- `outputs/model_comparison_forecasts.csv` — rolling one-month-ahead actuals and predictions.
- `outputs/model_comparison_metrics.json` — metrics in JSON form.
- `outputs/model_comparison.png` — test-period comparison chart.
- `outputs/model_comparison_with_training.png` — separate comparison chart including the training period.

## 6. Run validation tests

From the project directory:

```powershell
python -m unittest discover -s tests -v
```

## 7. Leakage safeguards

- Dates remain in chronological order; there is no random split.
- Each test month's actual is excluded from that month's model fit/prediction and is added to history only after that forecast, for later months.
- No transformation or outlier cap is fitted on test values.
- Random Forest and all other models use only history available before the forecast month.
- No daily zero-filling is performed because absent dates do not prove zero demand.

The fixed model settings are for comparison, not tuned settings. The eight-month rolling test is a small sample; obtain more history and use rolling-origin validation before deployment. This evaluation simulates refreshing a one-month-ahead forecast after each month closes; it is not an eight-month forecast issued all at once.
