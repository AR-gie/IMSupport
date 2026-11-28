"""Shared, leakage-aware workflow for the retail-daily-sales CSV."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "retail-daily-sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TRAIN_SHARE = 0.70
SEED = 42
SEASONAL_PERIOD = 12


def clean_sales_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean source rows before monthly aggregation."""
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


def aggregate_monthly_sales(clean: pd.DataFrame) -> pd.Series:
    """Aggregate observed units and reject months without source records."""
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


def load_monthly_sales(data_path: Path | str = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load, clean, and aggregate source rows into a complete monthly target."""
    raw = pd.read_csv(Path(data_path))
    clean = clean_sales_rows(raw)
    return clean, aggregate_monthly_sales(clean)


def chronological_split(
    series: pd.Series,
    train_share: float = TRAIN_SHARE,
) -> tuple[pd.Series, pd.Series]:
    """Split an ordered series without shuffling."""
    if not 0 < train_share < 1:
        raise ValueError("train_share must be between 0 and 1.")
    split_at = int(len(series) * train_share)
    if split_at < 2 or split_at >= len(series):
        raise ValueError("Not enough observations for the requested train/test split.")
    return series.iloc[:split_at].copy(), series.iloc[split_at:].copy()


def forecast_naive(train: pd.Series, forecast_index: pd.DatetimeIndex) -> pd.Series:
    """Repeat the last observed training value."""
    values = np.repeat(float(train.iloc[-1]), len(forecast_index))
    return pd.Series(values, index=forecast_index, name="Naive")


def forecast_seasonal_naive(
    train: pd.Series,
    forecast_index: pd.DatetimeIndex,
    period: int = SEASONAL_PERIOD,
) -> pd.Series:
    """Repeat the last observed annual cycle recursively."""
    history = train.astype(float).tolist()
    values = []
    for _ in forecast_index:
        prediction = float(history[-period])
        values.append(prediction)
        history.append(prediction)
    return pd.Series(values, index=forecast_index, name="Seasonal Naive")


def forecast_arima(train: pd.Series, forecast_index: pd.DatetimeIndex) -> pd.Series:
    """Fit the fixed non-seasonal ARIMA(1,1,1) specification on training only."""
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        fitted = ARIMA(train, order=(1, 1, 1)).fit()
    values = np.maximum(np.asarray(fitted.forecast(steps=len(forecast_index))), 0.0)
    return pd.Series(values, index=forecast_index, name="ARIMA(1,1,1)")


def forecast_sarima(train: pd.Series, forecast_index: pd.DatetimeIndex) -> pd.Series:
    """Fit SARIMA with a 12-month annual cycle on training only."""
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
        fitted.get_forecast(steps=len(forecast_index)).predicted_mean.to_numpy(),
        0.0,
    )
    return pd.Series(values, index=forecast_index, name="SARIMA(1,1,1)(1,1,1,12)")


def forecast_prophet(train: pd.Series, forecast_index: pd.DatetimeIndex) -> pd.Series:
    """Fit a conservative trend-only Prophet model; 16 training months cannot support annual seasonality."""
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


def _random_forest_features(history: pd.Series, date: pd.Timestamp) -> dict[str, float]:
    return {
        "lag_1": float(history.iloc[-1]),
        "lag_2": float(history.iloc[-2]),
        "lag_3": float(history.iloc[-3]),
        "mean_3": float(history.iloc[-3:].mean()),
        "month_sin": float(np.sin(2 * np.pi * (date.month - 1) / 12)),
        "month_cos": float(np.cos(2 * np.pi * (date.month - 1) / 12)),
    }


def forecast_random_forest(
    train: pd.Series,
    forecast_index: pd.DatetimeIndex,
) -> pd.Series:
    """Fit on lagged training data and recursively feed predictions, never test actuals."""
    features = []
    targets = []
    for i in range(3, len(train)):
        history = train.iloc[:i]
        features.append(_random_forest_features(history, train.index[i]))
        targets.append(float(train.iloc[i]))

    if len(features) < 5:
        raise ValueError(
            "Random Forest requires at least eight training months to create "
            "five lagged training examples."
        )

    feature_frame = pd.DataFrame(features)
    model = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(feature_frame, targets)

    history = train.astype(float).copy()
    predictions = []
    for date in forecast_index:
        row = pd.DataFrame([_random_forest_features(history, date)])
        prediction = max(float(model.predict(row)[0]), 0.0)
        predictions.append(prediction)
        history.loc[date] = prediction
    return pd.Series(predictions, index=forecast_index, name="Random Forest")


MODEL_FUNCTIONS = {
    "Naive": forecast_naive,
    "Seasonal Naive": forecast_seasonal_naive,
    "ARIMA": forecast_arima,
    "SARIMA": forecast_sarima,
    "Prophet": forecast_prophet,
    "Random Forest": forecast_random_forest,
}


def forecast_all(
    train: pd.Series,
    forecast_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Run all six fixed model specifications using only the supplied training series."""
    predictions = {
        name: function(train, forecast_index)
        for name, function in MODEL_FUNCTIONS.items()
    }
    return pd.DataFrame(predictions, index=forecast_index)


def walk_forward_forecast(
    train: pd.Series,
    actual: pd.Series,
    forecast_function: Callable[[pd.Series, pd.DatetimeIndex], pd.Series],
) -> pd.Series:
    """Forecast each next month before adding that month's actual to history."""
    if train.empty or actual.empty:
        raise ValueError("Training and actual series must both contain observations.")
    if not train.index.is_monotonic_increasing or not actual.index.is_monotonic_increasing:
        raise ValueError("Training and actual dates must be in chronological order.")

    history = train.astype(float).copy()
    predictions = []
    for date, observed in actual.items():
        if history.index[-1] >= date:
            raise ValueError("Every forecast date must be later than available history.")

        forecast_index = pd.DatetimeIndex([date])
        forecast = forecast_function(history, forecast_index)
        if not forecast.index.equals(forecast_index):
            raise ValueError("A model must return one forecast for the requested date.")
        prediction = float(forecast.iloc[0])
        if not np.isfinite(prediction):
            raise ValueError(f"Model returned a non-finite forecast for {date}.")

        predictions.append(prediction)
        history.loc[date] = float(observed)

    return pd.Series(predictions, index=actual.index, name="Forecast")


def walk_forward_forecast_all(
    train: pd.Series,
    actual: pd.Series,
) -> pd.DataFrame:
    """Evaluate every model with one-step forecasts refreshed after each actual."""
    forecasts = {
        name: walk_forward_forecast(train, actual, function)
        for name, function in MODEL_FUNCTIONS.items()
    }
    return pd.DataFrame(forecasts, index=actual.index)


def calculate_metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, float | int]:
    """Calculate scale-dependent errors and WAPE; no zero-valued monthly actuals are expected."""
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
            (actual_values[nonzero] - forecast_values[nonzero]) / actual_values[nonzero]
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


def compare_models(
    actual: pd.Series,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    """Return one metrics row per named forecast, sorted by WAPE."""
    rows = []
    for model_name in forecasts.columns:
        rows.append({
            "Model": model_name,
            **calculate_metrics(actual, forecasts[model_name]),
        })
    return pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)


def save_model_outputs(
    model_name: str,
    train: pd.Series,
    actual: pd.Series,
    forecast: pd.Series,
) -> dict[str, float | int]:
    """Write one model's forecasts, metrics, and test-only/full-history charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = calculate_metrics(actual, forecast)
    frame = pd.DataFrame({"Actual": actual, "Forecast": forecast})
    frame.to_csv(OUTPUT_DIR / f"{model_name.lower().replace(' ', '_')}_forecast.csv")
    (OUTPUT_DIR / f"{model_name.lower().replace(' ', '_')}_metrics.json").write_text(
        json.dumps({"model": model_name, **result}, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(actual.index, actual.values, marker="o", label="Actual")
    ax.plot(forecast.index, forecast.values, marker="o", label="Forecast")
    ax.axvline(forecast.index[0], color="gray", linestyle="--", label="Train/test boundary")
    ax.set(
        title=f"{model_name}: rolling forecast "
        f"(WAPE-based accuracy {result['WAPE_accuracy']:.1%}; "
        f"MAPE-based accuracy {result['MAPE_accuracy']:.1%})",
        xlabel="Month",
        ylabel="Units sold",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name.lower().replace(' ', '_')}_forecast.png", dpi=160)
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
    fig.savefig(
        OUTPUT_DIR / f"{model_name.lower().replace(' ', '_')}_forecast_with_training.png",
        dpi=160,
    )
    plt.close(fig)
    return result


def save_comparison_outputs(
    train: pd.Series,
    actual: pd.Series,
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    """Save model ranking, forecast data, metrics, and test/full-history charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison = compare_models(actual, forecasts)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    forecasts.assign(Actual=actual).to_csv(OUTPUT_DIR / "model_comparison_forecasts.csv")
    (OUTPUT_DIR / "model_comparison_metrics.json").write_text(
        comparison.to_json(orient="records", indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(actual.index, actual.values, marker="o", color="black", linewidth=2, label="Actual")
    for column in forecasts.columns:
        ax.plot(forecasts.index, forecasts[column], marker=".", label=column)
    ax.axvline(forecasts.index[0], color="gray", linestyle="--", label="Train/test boundary")
    ax.set(title="Monthly units sold: six-model comparison", xlabel="Month", ylabel="Units sold")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    history = pd.concat([train, actual])
    ax.plot(
        history.index,
        history.values,
        marker="o",
        color="black",
        linewidth=2,
        label="Actual (training + test)",
    )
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
    ax.axvline(actual.index[0], color="gray", linestyle="--", label="Train/test boundary")
    ax.set(
        title="Full history: monthly actuals and rolling forecasts",
        xlabel="Month",
        ylabel="Units sold",
    )
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison_with_training.png", dpi=160)
    plt.close(fig)
    return comparison


def get_split() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the clean monthly series and apply the fixed chronological 70/30 split."""
    cleaned, monthly = load_monthly_sales()
    train, test = chronological_split(monthly)
    return cleaned, train, test
