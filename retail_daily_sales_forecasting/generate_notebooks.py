from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"

SETUP = r"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

candidate_roots = [Path.cwd(), *Path.cwd().parents]
PROJECT_ROOT = next(
    root for root in candidate_roots
    if (root / "retail-daily-sales.csv").is_file()
)
DATA_PATH = PROJECT_ROOT / "retail-daily-sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
"""

DATA_HELPERS = r"""
def clean_sales_rows(raw):
    required = {
        "date", "store_id", "store_region", "product_category",
        "product_name", "units_sold", "unit_price", "total_revenue",
        "discount_pct",
    }
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    clean = raw.copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    for column in ("units_sold", "unit_price", "total_revenue", "discount_pct"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean = clean.drop_duplicates()
    clean = clean.dropna(subset=["date", "units_sold"])
    clean = clean[clean["units_sold"] >= 0]
    if clean.empty:
        raise ValueError("No rows with valid dates and non-negative units_sold remain.")
    return clean


def aggregate_monthly_sales(clean):
    clean["month"] = clean["date"].dt.to_period("M")
    monthly = clean.groupby("month")["units_sold"].sum().sort_index()
    full_months = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    if not monthly.index.equals(full_months):
        absent = full_months.difference(monthly.index)
        raise ValueError(
            "The source has months with no observed records; refusing to treat them "
            f"as zero-sales months. Missing months: {list(map(str, absent))}"
        )
    monthly.index = monthly.index.to_timestamp(how="start")
    monthly.name = "units_sold"
    return monthly.astype(float)


def chronological_split(series, train_share=0.70):
    if not 0 < train_share < 1:
        raise ValueError("train_share must be between 0 and 1.")
    split_at = int(len(series) * train_share)
    if split_at < 2 or split_at >= len(series):
        raise ValueError("Not enough observations for the requested train/test split.")
    return series.iloc[:split_at].copy(), series.iloc[split_at:].copy()
"""

OUTPUT_HELPERS = r"""
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual, forecast):
    actual_values = np.asarray(actual, dtype=float)
    forecast_values = np.asarray(forecast, dtype=float)
    denominator = np.abs(actual_values).sum()
    wape_value = (
        float(np.abs(actual_values - forecast_values).sum() / denominator)
        if denominator
        else float("nan")
    )
    nonzero = actual_values != 0
    mape_value = (
        float(np.mean(np.abs(
            (actual_values[nonzero] - forecast_values[nonzero])
            / actual_values[nonzero]
        )))
        if nonzero.any()
        else float("nan")
    )
    return {
        "RMSE": float(mean_squared_error(actual_values, forecast_values) ** 0.5),
        "MAE": float(mean_absolute_error(actual_values, forecast_values)),
        "R2": float(r2_score(actual_values, forecast_values)),
        "WAPE": wape_value,
        "WAPE_accuracy": 1.0 - wape_value,
        "MAPE": mape_value,
        "MAPE_accuracy": 1.0 - mape_value,
        "n_test_months": int(len(actual_values)),
    }


def walk_forward_forecast(train, actual, forecast_function):
    history = train.astype(float).copy()
    predictions = []
    for date, observed in actual.items():
        if history.index[-1] >= date:
            raise ValueError("Forecast dates must follow all available history.")
        forecast_index = pd.DatetimeIndex([date])
        forecast = forecast_function(history, forecast_index)
        if not forecast.index.equals(forecast_index):
            raise ValueError("Each model must return one forecast for the requested date.")
        prediction = float(forecast.iloc[0])
        if not np.isfinite(prediction):
            raise ValueError(f"Non-finite forecast for {date}.")
        predictions.append(prediction)
        history.loc[date] = float(observed)
    return pd.Series(predictions, index=actual.index, name="Forecast")


def save_model_outputs(model_name, train, actual, forecast):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = calculate_metrics(actual, forecast)
    model_key = model_name.lower().replace(" ", "_")
    frame = pd.DataFrame({"Actual": actual, "Forecast": forecast})
    frame.to_csv(OUTPUT_DIR / f"{model_key}_forecast.csv")
    (OUTPUT_DIR / f"{model_key}_metrics.json").write_text(
        json.dumps({"model": model_name, **result}, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual.index, actual.values, marker="o", label="Actual")
    ax.plot(forecast.index, forecast.values, marker="o", label="Forecast")
    ax.axvline(forecast.index[0], color="gray", linestyle="--", label="Train/test boundary")
    ax.set(
        title=f"{model_name}: one-month-ahead rolling forecast "
        f"(WAPE-based accuracy {result['WAPE_accuracy']:.1%}; "
        f"MAPE-based accuracy {result['MAPE_accuracy']:.1%})",
        xlabel="Month",
        ylabel="Units sold",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_key}_forecast.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    history = pd.concat([train, actual])
    ax.plot(history.index, history.values, marker="o", color="black", label="Actual")
    ax.plot(forecast.index, forecast.values, marker="o", label="Rolling forecast")
    ax.axvline(actual.index[0], color="gray", linestyle="--", label="Train/test boundary")
    ax.set(
        title=f"{model_name}: full history and rolling forecast "
        f"(WAPE-based accuracy {result['WAPE_accuracy']:.1%}; "
        f"MAPE-based accuracy {result['MAPE_accuracy']:.1%})",
        xlabel="Month",
        ylabel="Units sold",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_key}_forecast_with_training.png", dpi=160)
    plt.close(fig)
    return result
"""

COMPARISON_HELPERS = r"""
def walk_forward_forecast_all(train, actual):
    model_functions = {
        "Naive": forecast_naive,
        "Seasonal Naive": forecast_seasonal_naive,
        "ARIMA": forecast_arima,
        "SARIMA": forecast_sarima,
        "Prophet": forecast_prophet,
        "Random Forest": forecast_random_forest,
    }
    predictions = {
        name: walk_forward_forecast(train, actual, function)
        for name, function in model_functions.items()
    }
    return pd.DataFrame(predictions, index=actual.index)


def compare_models(actual, forecasts):
    rows = []
    for model_name in forecasts.columns:
        rows.append({
            "Model": model_name,
            **calculate_metrics(actual, forecasts[model_name]),
        })
    return pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)


def save_comparison_outputs(train, actual, forecasts):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison = compare_models(actual, forecasts)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    forecasts.assign(Actual=actual).to_csv(
        OUTPUT_DIR / "model_comparison_forecasts.csv"
    )
    (OUTPUT_DIR / "model_comparison_metrics.json").write_text(
        comparison.to_json(orient="records", indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(actual.index, actual.values, marker="o", color="black",
            linewidth=2, label="Actual")
    for column in forecasts.columns:
        accuracy = comparison.loc[
            comparison["Model"] == column, "WAPE_accuracy"
        ].iloc[0]
        ax.plot(
            forecasts.index,
            forecasts[column],
            marker=".",
            label=f"{column} ({accuracy:.1%} WAPE-based accuracy)",
        )
    ax.axvline(forecasts.index[0], color="gray", linestyle="--",
               label="Train/test boundary")
    ax.set(title="Monthly units sold: rolling one-month-ahead forecasts",
           xlabel="Month", ylabel="Units sold")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    history = pd.concat([train, actual])
    ax.plot(history.index, history.values, marker="o", color="black",
            linewidth=2, label="Actual (training + test)")
    for column in forecasts.columns:
        accuracy = comparison.loc[
            comparison["Model"] == column, "WAPE_accuracy"
        ].iloc[0]
        ax.plot(
            forecasts.index,
            forecasts[column],
            marker=".",
            label=f"{column} ({accuracy:.1%} WAPE-based accuracy)",
        )
    ax.axvline(actual.index[0], color="gray", linestyle="--",
               label="Train/test boundary")
    ax.set(title="Full history: monthly actuals and rolling forecasts",
           xlabel="Month", ylabel="Units sold")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison_with_training.png", dpi=160)
    plt.close(fig)
    return comparison
"""

MODELS = [
    ("01_naive", "Naive", "forecast_naive"),
    ("02_seasonal_naive", "Seasonal Naive", "forecast_seasonal_naive"),
    ("03_arima", "ARIMA", "forecast_arima"),
    ("04_sarima", "SARIMA", "forecast_sarima"),
    ("05_prophet", "Prophet", "forecast_prophet"),
    ("06_random_forest", "Random Forest", "forecast_random_forest"),
]

MODEL_CODE = {
    "forecast_naive": r"""
def forecast_naive(train, forecast_index):
    values = np.repeat(float(train.iloc[-1]), len(forecast_index))
    return pd.Series(values, index=forecast_index, name="Naive")
""",
    "forecast_seasonal_naive": r"""
SEASONAL_PERIOD = 12


def forecast_seasonal_naive(train, forecast_index):
    history = train.astype(float).tolist()
    values = []
    for _ in forecast_index:
        prediction = float(history[-SEASONAL_PERIOD])
        values.append(prediction)
        history.append(prediction)
    return pd.Series(values, index=forecast_index, name="Seasonal Naive")
""",
    "forecast_arima": r"""
from statsmodels.tsa.arima.model import ARIMA


def forecast_arima(train, forecast_index):
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        fitted = ARIMA(train, order=(1, 1, 1)).fit()
    values = np.maximum(
        np.asarray(fitted.forecast(steps=len(forecast_index))), 0.0
    )
    return pd.Series(values, index=forecast_index, name="ARIMA(1,1,1)")
""",
    "forecast_sarima": r"""
from statsmodels.tsa.statespace.sarimax import SARIMAX

SEASONAL_PERIOD = 12


def forecast_sarima(train, forecast_index):
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, SEASONAL_PERIOD),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        fitted = model.fit(disp=False, maxiter=300)
    values = np.maximum(
        fitted.get_forecast(steps=len(forecast_index))
        .predicted_mean.to_numpy(),
        0.0,
    )
    return pd.Series(
        values, index=forecast_index, name="SARIMA(1,1,1)(1,1,1,12)"
    )
""",
    "forecast_prophet": r"""
from prophet import Prophet


def forecast_prophet(train, forecast_index):
    frame = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(
        weekly_seasonality=False,
        daily_seasonality=False,
        yearly_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.05,
    )
    model.fit(frame)
    future = pd.DataFrame({"ds": forecast_index})
    values = np.maximum(model.predict(future)["yhat"].to_numpy(), 0.0)
    return pd.Series(values, index=forecast_index, name="Prophet")
""",
    "forecast_random_forest": r"""
from sklearn.ensemble import RandomForestRegressor

SEED = 42


def random_forest_features(history, date):
    return {
        "lag_1": float(history.iloc[-1]),
        "lag_2": float(history.iloc[-2]),
        "lag_3": float(history.iloc[-3]),
        "mean_3": float(history.iloc[-3:].mean()),
        "month_sin": float(np.sin(2 * np.pi * (date.month - 1) / 12)),
        "month_cos": float(np.cos(2 * np.pi * (date.month - 1) / 12)),
    }


def forecast_random_forest(train, forecast_index):
    features = []
    targets = []
    for i in range(3, len(train)):
        history = train.iloc[:i]
        features.append(random_forest_features(history, train.index[i]))
        targets.append(float(train.iloc[i]))

    if len(features) < 5:
        raise ValueError(
            "Random Forest requires at least eight training months to create "
            "five lagged training examples."
        )

    model = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(pd.DataFrame(features), targets)

    history = train.astype(float).copy()
    predictions = []
    for date in forecast_index:
        row = pd.DataFrame([random_forest_features(history, date)])
        prediction = max(float(model.predict(row)[0]), 0.0)
        predictions.append(prediction)
        history.loc[date] = prediction
    return pd.Series(predictions, index=forecast_index, name="Random Forest")
""",
}

MODEL_NOTES = {
    "Naive": (
        "Repeats the final observed training month for every forecast month. "
        "It is a transparent persistence baseline and does not model trend or seasonality."
    ),
    "Seasonal Naive": (
        "Repeats the last observed 12-month pattern. The 16-month training set provides "
        "only one observation of most calendar months, so this annual baseline is weakly supported."
    ),
    "ARIMA": (
        "Uses the fixed ARIMA(1,1,1) specification. Parameters are fitted only to the "
        "16 training months; this is a fixed benchmark, not a test-tuned model."
    ),
    "SARIMA": (
        "Uses SARIMA(1,1,1)(1,1,1,12). Sixteen training months are short for estimating "
        "a yearly seasonal model; warnings and unstable estimates are possible."
    ),
    "Prophet": (
        "Uses a conservative additive trend-only specification. Yearly seasonality is "
        "disabled because 16 months cannot establish a reliable annual curve."
    ),
    "Random Forest": (
        "Uses lagged values and calendar-month features. During the multi-step forecast, "
        "it can feed its own predictions into later lag features. In this notebook's "
        "one-month-ahead evaluation, the next forecast is refreshed after the prior "
        "month's actual becomes available."
    ),
}

RAW_INSPECTION = r"""
raw = pd.read_csv(DATA_PATH)
print(f"Raw shape: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
display(raw.head())

inspection = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "distinct_non_null": raw.nunique(dropna=True),
})
display(inspection)
print(f"Exact duplicate rows: {raw.duplicated().sum():,}")
print("Raw date span:", raw["date"].min(), "to", raw["date"].max())
"""

CLEANING = r"""
cleaned = clean_sales_rows(raw)
monthly = aggregate_monthly_sales(cleaned)

parsed_dates = pd.to_datetime(raw["date"], errors="coerce")
parsed_units = pd.to_numeric(raw["units_sold"], errors="coerce")
cleaning_summary = pd.Series({
    "raw rows": len(raw),
    "exact duplicate rows": int(raw.duplicated().sum()),
    "invalid/missing dates": int(parsed_dates.isna().sum()),
    "missing/non-numeric units": int(parsed_units.isna().sum()),
    "negative-unit rows": int((parsed_units < 0).sum()),
    "clean rows retained": len(cleaned),
    "rows removed overall": len(raw) - len(cleaned),
    "distinct observed days": int(cleaned["date"].dt.normalize().nunique()),
    "monthly observations": len(monthly),
}, name="count")
display(cleaning_summary.to_frame())

print("Cleaning: parse dates and numeric fields; remove exact duplicates;")
print("drop rows without a valid date/units_sold; reject negative units_sold.")
print("Aggregation: sum observed units by month; missing months raise an error.")
print("No missing daily dates are filled with zero.")
print("Cleaned sample:")
display(cleaned.head())
print("Monthly target summary:")
display(monthly.describe().to_frame(name="units_sold"))
display(monthly.rename("units_sold").to_frame())
"""

SPLIT = r"""
train, test = chronological_split(monthly)
split_summary = pd.DataFrame(
    [
        {
            "partition": "train",
            "first_month": train.index.min().strftime("%Y-%m"),
            "last_month": train.index.max().strftime("%Y-%m"),
            "months": len(train),
            "mean_units": train.mean(),
            "min_units": train.min(),
            "max_units": train.max(),
        },
        {
            "partition": "test",
            "first_month": test.index.min().strftime("%Y-%m"),
            "last_month": test.index.max().strftime("%Y-%m"),
            "months": len(test),
            "mean_units": test.mean(),
            "min_units": test.min(),
            "max_units": test.max(),
        },
    ]
)
display(split_summary)
assert train.index.max() < test.index.min()
"""

EDA_CHARTS = r"""
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

axes[0, 0].plot(monthly.index, monthly.values, marker="o", color="steelblue")
axes[0, 0].axvline(test.index[0], color="black", linestyle="--", label="Train/test boundary")
axes[0, 0].set(title="Monthly units sold over time", xlabel="Month", ylabel="Units sold")
axes[0, 0].legend()

axes[0, 1].hist(monthly.values, bins=8, color="darkseagreen", edgecolor="white")
axes[0, 1].set(title="Monthly total distribution", xlabel="Units sold", ylabel="Month count")

seasonal_profile = monthly.groupby(monthly.index.month).mean()
axes[1, 0].bar(seasonal_profile.index, seasonal_profile.values, color="mediumpurple")
axes[1, 0].set(
    title="Mean units by calendar month (only two years)",
    xlabel="Calendar month",
    ylabel="Mean units sold",
    xticks=range(1, 13),
)

axes[1, 1].bar(
    ["Train", "Test"],
    [train.mean(), test.mean()],
    color=["steelblue", "darkorange"],
)
axes[1, 1].set(title="Partition means (descriptive only)", ylabel="Mean units sold")

fig.suptitle("Exploratory charts — test values are displayed for context only")
fig.tight_layout()
plt.show()
"""


def markdown(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def notebook(cells, title):
    doc = nbf.v4.new_notebook()
    doc.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    doc.cells = [
        markdown(
            f"# {title}\n\n"
            "This notebook contains its own data-preparation and forecasting code. "
            "It reads the project-local CSV and uses installed Python packages, but "
            "does not import retail_forecasting.py or another project source file."
        ),
        *cells,
    ]
    return doc


def common_workflow(include_output_helpers=False):
    helpers = DATA_HELPERS
    if include_output_helpers:
        helpers += "\n\n" + OUTPUT_HELPERS
    return [
        markdown(
            "## 1. Imports and project setup\n\n"
            "The code in this notebook is self-contained; only the CSV and installed "
            "third-party packages are external dependencies."
        ),
        code(SETUP),
        markdown(
            "## 2. Notebook-local data and scoring helpers\n\n"
            "These functions are defined here rather than imported from another project file."
        ),
        code(helpers),
        markdown("## 3. Load and inspect the raw data"),
        code(RAW_INSPECTION),
        markdown(
            "## 4. Clean rows and build the monthly target\n\n"
            "The target is monthly total `units_sold`. Sparse daily records are not "
            "filled with assumed zero-sales dates."
        ),
        code(CLEANING),
        markdown(
            "## 5. Chronological split and exploratory analysis\n\n"
            "The first 16 months initialize the models; the final 8 months are evaluated "
            "as one-month-ahead rolling forecasts. Each month's actual is added to history "
            "only after its forecast has been issued."
        ),
        code(SPLIT),
        code(EDA_CHARTS),
    ]


def save(name, cells, title):
    nbf.write(notebook(cells, title), NOTEBOOK_DIR / f"{name}.ipynb")


def create_model_notebook(file_stem, model_name, function_name):
    cells = common_workflow(include_output_helpers=True)
    cells.extend(
        [
            markdown(
                f"## 6. Define this notebook's {model_name} model\n\n"
                f"{MODEL_NOTES[model_name]}\n\n"
                "The full forecasting function is defined in the next cell; it is not "
                "imported from retail_forecasting.py."
            ),
            code(MODEL_CODE[function_name]),
            markdown(
                f"## 7. Fit {model_name} and forecast\n\n"
                "For each test month, the model receives history only through the previous "
                "month and predicts one month ahead. After that prediction is recorded, "
                "the actual for that month is added to history before forecasting the next."
            ),
            code(
                f"forecast = walk_forward_forecast(train, test, {function_name})\n"
                f"metrics = save_model_outputs({model_name!r}, train, test, forecast)\n"
                "print('Forecast metrics:', metrics)\n"
            ),
            markdown(
                "## 8. Evaluate the rolling forecasts\n\n"
                "Errors are computed after the forecasts have been generated. A positive "
                "signed error means the forecast was above actual sales."
            ),
            code(
                "evaluation = pd.DataFrame({\n"
                "    'Actual': test,\n"
                "    'Forecast': forecast,\n"
                "    'Signed error (forecast - actual)': forecast - test,\n"
                "    'Absolute error': (forecast - test).abs(),\n"
                "    'Absolute percentage error': np.where(\n"
                "        test.to_numpy() != 0,\n"
                "        (forecast - test).abs().to_numpy() / test.abs().to_numpy(),\n"
                "        np.nan,\n"
                "    ),\n"
                "})\n"
                "display(evaluation.round(3))\n"
                "display(pd.Series(metrics, name='value').to_frame())"
            ),
            markdown("## 9. Forecast charts and error diagnostics"),
            code(
                "chart_path = OUTPUT_DIR / "
                f"{(model_name.lower().replace(' ', '_') + '_forecast.png')!r}\n"
                "display(Image(filename=str(chart_path)))\n\n"
                "full_history_chart_path = OUTPUT_DIR / "
                f"{(model_name.lower().replace(' ', '_') + '_forecast_with_training.png')!r}\n"
                "display(Image(filename=str(full_history_chart_path)))\n\n"
                "errors = test - forecast\n"
                "fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)\n"
                "axes[0].plot(test.index, errors, marker='o', color='firebrick')\n"
                "axes[0].axhline(0, color='black', linewidth=1)\n"
                "axes[0].set(title='Forecast errors by month (actual - forecast)', ylabel='Units')\n"
                "axes[1].bar(test.index, errors, color=np.where(errors >= 0, 'seagreen', 'tomato'))\n"
                "axes[1].axhline(0, color='black', linewidth=1)\n"
                "axes[1].set(xlabel='Month', ylabel='Units')\n"
                "fig.tight_layout()\n"
                "plt.show()"
            ),
            markdown(
                "## 10. Saved outputs and leakage review\n\n"
                f"The forecast table, metrics JSON, and forecast-vs-actual chart are saved "
                f"under `outputs/` for {model_name}, including a separate chart with the "
                "training history. Each forecast uses only observations "
                "available before that forecast month; later months are never predictors "
                "for earlier ones."
            ),
            code(
                "display(evaluation.to_csv(index=True).splitlines()[:4])\n"
                "print('Output directory:', OUTPUT_DIR)"
            ),
        ]
    )
    save(file_stem, cells, f"{model_name} forecast workflow")


def main():
    NOTEBOOK_DIR.mkdir(exist_ok=True)

    save(
        "00_data_exploration",
        common_workflow()
        + [
            markdown(
                "## 6. Save the prepared series\n\n"
                "This output is the reproducible target used by each model notebook."
            ),
            code(
                "monthly.rename('units_sold').to_csv(\n"
                "    OUTPUT_DIR / 'monthly_units_sold.csv', header=True\n"
                ")\n"
                "print('Saved:', OUTPUT_DIR / 'monthly_units_sold.csv')"
            ),
        ],
        "Data inspection, cleaning, and exploration",
    )

    for file_stem, model_name, function_name in MODELS:
        create_model_notebook(file_stem, model_name, function_name)

    all_model_definitions = "\n\n".join(
        MODEL_CODE[function_name]
        for _, _, function_name in MODELS
    )
    comparison_cells = common_workflow(include_output_helpers=True)
    comparison_cells.extend(
        [
            markdown(
                "## 6. Define all six forecasting models\n\n"
                "All six model functions are defined in this notebook, then evaluated "
                "using the same one-month-ahead rolling schedule."
            ),
            code(all_model_definitions + "\n\n" + COMPARISON_HELPERS),
            markdown(
                "## 7. Forecast and compare the models\n\n"
                "Each test month is forecast using only earlier observations. Its actual "
                "is added to history only after that forecast, so the next forecast can "
                "respond to the newly observed month. The models are not tuned on the test."
            ),
            code(
                "forecasts = walk_forward_forecast_all(train, test)\n"
                "comparison = save_comparison_outputs(train, test, forecasts)\n"
                "comparison_display = comparison.copy()\n"
                "comparison_display['WAPE (%)'] = comparison_display['WAPE'] * 100\n"
                "comparison_display['WAPE-based accuracy (%)'] = comparison_display['WAPE_accuracy'] * 100\n"
                "comparison_display['MAPE (%)'] = comparison_display['MAPE'] * 100\n"
                "comparison_display['MAPE-based accuracy (%)'] = comparison_display['MAPE_accuracy'] * 100\n"
                "comparison_display = comparison_display.drop(columns=['WAPE', 'WAPE_accuracy', 'MAPE', 'MAPE_accuracy'])\n"
                "display(comparison_display.round(2))"
            ),
            markdown(
                "## 8. Compare predictions and error measures\n\n"
                "This short holdout requires cautious interpretation. WAPE weights "
                "months by sales volume; MAPE weights each non-zero month equally. "
                "MAE is in units, RMSE penalizes large misses more, and R-squared is a "
                "test-mean-relative diagnostic rather than a business accuracy score. "
                "Both WAPE-based accuracy (1 - WAPE) and MAPE-based accuracy "
                "(1 - MAPE) are relative-error complements, not hit rates."
            ),
            code(
                "display(forecasts.assign(Actual=test).round(2))\n"
                "display(Image(filename=str(OUTPUT_DIR / 'model_comparison.png')))\n"
                "display(Image(filename=str(OUTPUT_DIR / 'model_comparison_with_training.png')))\n"
                "fig, ax = plt.subplots(figsize=(11, 5))\n"
                "comparison.set_index('Model')[['WAPE_accuracy', 'MAPE_accuracy']].mul(100).rename(columns={'WAPE_accuracy': 'WAPE-based accuracy (1 - WAPE)', 'MAPE_accuracy': 'MAPE-based accuracy (1 - MAPE)'}).plot.bar(ax=ax)\n"
                "ax.set(title='WAPE- and MAPE-based accuracy by model', ylabel='Score (%)', xlabel='')\n"
                "ax.tick_params(axis='x', rotation=30)\n"
                "fig.tight_layout()\n"
                "plt.show()"
            ),
            markdown(
                "## 9. Leakage check and output locations\n\n"
                "The first test month is forecast from the 16 training months. For each "
                "later month, only actuals from months already completed are added to "
                "history. The current month's actual is attached only after its forecast."
            ),
            code(
                "assert forecasts.index.equals(test.index)\n"
                "assert train.index.max() < test.index.min()\n"
                "assert forecasts.notna().all().all()\n"
                "print('Each forecast was issued before its own actual was added to history.')\n"
                "print('Output directory:', OUTPUT_DIR)"
            ),
        ]
    )
    save("07_model_comparison", comparison_cells, "Six-model benchmark workflow")


if __name__ == "__main__":
    main()
