import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX


SEED = 42
TRAIN_SIZE = 0.70
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Online Retail.xlsx"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)

UK_HOLIDAY_CLOSURES = pd.to_datetime([
    "2010-12-27", "2010-12-28", "2010-12-29", "2010-12-30", "2010-12-31",
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29", "2011-05-02",
    "2011-05-30", "2011-08-29", "2011-12-26", "2011-12-27", "2011-12-28",
])


def is_closed_day(date):
    date = pd.Timestamp(date).normalize()
    return date.dayofweek == 5 or date in UK_HOLIDAY_CLOSURES


def wape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denominator = np.abs(actual).sum()
    return np.abs(actual - forecast).sum() / denominator if denominator else np.nan


def mape_open(actual, forecast):
    mask = np.asarray(actual) > 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs(
        (np.asarray(actual)[mask] - np.asarray(forecast)[mask])
        / np.asarray(actual)[mask]
    ))


def metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    rmse = mean_squared_error(actual, forecast) ** 0.5
    mae = mean_absolute_error(actual, forecast)
    r2 = r2_score(actual, forecast)
    wape_value = wape(actual, forecast)
    open_mask = actual > 0
    mape_value = mape_open(actual, forecast)
    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
        "WAPE": round(wape_value, 6),
        "Accuracy_WAPE": round(1 - wape_value, 6),
        "MAPE_open_days": round(mape_value, 6),
        "Accuracy_MAPE_open_days": round(1 - mape_value, 6),
        "Open_days": int(open_mask.sum()),
        "Closed_days": int(len(actual) - open_mask.sum()),
    }


def load_series():
    df = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].fillna("").astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.dropna(subset=["InvoiceDate"])

    daily = df.groupby(df["InvoiceDate"].dt.normalize())["Quantity"].sum()
    daily.index = pd.DatetimeIndex(daily.index)
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_index, fill_value=0.0).astype(float)
    return daily


def split_series(series):
    split_index = int(len(series) * TRAIN_SIZE)
    train = series.iloc[:split_index]
    test = series.iloc[split_index:]
    return train, test


def cap_training_spikes(train):
    cap = float(train.quantile(0.99))
    capped_train = train.clip(upper=cap)
    return cap, capped_train


def naive_forecast(train, test):
    return pd.Series(train.iloc[-1], index=test.index)


def sarima_forecast(train, test):
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=100)
    forecast = fitted.get_forecast(steps=len(test)).predicted_mean
    forecast.index = test.index
    return forecast.clip(lower=0)


def prophet_forecast(train, test):
    frame = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.10,
    )
    model.add_country_holidays(country_name="UK")
    model.fit(frame)
    future = pd.DataFrame({"ds": test.index})
    forecast = model.predict(future)["yhat"].values
    return pd.Series(np.maximum(forecast, 0), index=test.index)


def build_rf_features(series):
    frame = pd.DataFrame({"y": series})
    frame["lag_1"] = frame["y"].shift(1)
    frame["lag_7"] = frame["y"].shift(7)
    frame["lag_14"] = frame["y"].shift(14)
    frame["lag_28"] = frame["y"].shift(28)
    frame["rolling_7"] = frame["y"].rolling(7).mean().shift(1)
    frame["rolling_28"] = frame["y"].rolling(28).mean().shift(1)
    frame["dow"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_closed"] = frame.index.map(is_closed_day).astype(int)
    frame["sales_level_7"] = frame["y"].shift(1) / frame["rolling_7"].replace(0, np.nan)
    return frame


def extra_trees_forecast(train, test):
    combined = pd.concat([train, test])
    working = build_rf_features(combined)
    feature_columns = [
        "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_28",
        "dow", "month", "is_closed", "sales_level_7",
    ]
    train_rows = working.loc[train.index].dropna()
    model = ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(train_rows[feature_columns], train_rows["y"])

    history = train.copy()
    predictions = []
    for date in test.index:
        row = build_rf_features(pd.concat([history, pd.Series(index=pd.DatetimeIndex([date]), dtype=float)]))
        row = row.loc[[date]]
        if row[feature_columns].isna().any(axis=None):
            predictions.append(history.iloc[-7:].mean())
        else:
            prediction = model.predict(row[feature_columns])[0]
            predictions.append(max(float(prediction), 0))
        history.loc[date] = predictions[-1]
    return pd.Series(predictions, index=test.index)


def apply_closed_days(forecast, test):
    forecast = forecast.copy()
    for date in test.index:
        if is_closed_day(date):
            forecast.loc[date] = 0.0
    return forecast


def weekly_metrics(actual, forecasts):
    rows = []
    combined = pd.DataFrame({"Actual": actual}).join(
        pd.DataFrame(forecasts)
    )
    weekly = combined.resample("W-SUN").sum()
    for model in forecasts:
        value = wape(weekly["Actual"], weekly[model])
        rows.append({
            "Model": model,
            "Weekly_WAPE": round(value, 6),
            "Weekly_Accuracy": round(1 - value, 6),
        })
    return pd.DataFrame(rows).sort_values("Weekly_WAPE")


def save_forecasts(test, forecasts):
    frame = pd.DataFrame({"Actual": test})
    for name, values in forecasts.items():
        frame[name] = values
    frame.to_csv(OUTPUT_DIR / "forecasts.csv", index=True)
    return frame


def run():
    series = load_series()
    train, test = split_series(series)
    cap, _ = cap_training_spikes(train)
    train = train.clip(upper=cap)
    test = test.clip(upper=cap)

    forecasts = {
        "Naive": apply_closed_days(naive_forecast(train, test), test),
        "SARIMA": apply_closed_days(sarima_forecast(train, test), test),
        "Prophet": apply_closed_days(prophet_forecast(train, test), test),
        "Extra Trees": apply_closed_days(extra_trees_forecast(train, test), test),
    }

    equal_ensemble = sum(forecasts[name] for name in ["SARIMA", "Prophet", "Extra Trees"]) / 3
    forecasts["Constrained Ensemble"] = apply_closed_days(equal_ensemble, test)

    forecast_frame = save_forecasts(test, forecasts)

    rows = []
    open_mask = np.asarray(test) > 0
    open_actual = test.loc[open_mask]
    for name, forecast in forecasts.items():
        daily_result = metrics(test, forecast)
        open_forecast = forecast.loc[open_mask]
        open_result = metrics(open_actual, open_forecast)
        rows.append({
            "Model": name,
            **daily_result,
            "Open_MAPE": open_result["MAPE_open_days"],
            "Open_Accuracy_MAPE": open_result["Accuracy_MAPE_open_days"],
        })
    benchmark = pd.DataFrame(rows).sort_values("WAPE")
    benchmark.to_csv(OUTPUT_DIR / "benchmark.csv", index=False)

    weekly = weekly_metrics(test, forecasts)
    weekly.to_csv(OUTPUT_DIR / "weekly_metrics.csv", index=False)

    plt.figure(figsize=(12, 7))
    plt.plot(test.index, test.values, label="Actual", color="black", linewidth=2)
    for name in ["SARIMA", "Prophet", "Extra Trees", "Constrained Ensemble"]:
        plt.plot(test.index, forecasts[name].values, label=name)
    plt.axvline(test.index[0], color="gray", linestyle="--")
    plt.title("Isolated Accuracy Experiment - Actual vs Forecast")
    plt.xlabel("Date")
    plt.ylabel("Units sold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "forecast_comparison.png", dpi=180)
    plt.close()

    summary = {
        "experiment": "Isolated accuracy experiment",
        "seed": SEED,
        "data_file": DATA_FILE.name,
        "train_size": TRAIN_SIZE,
        "n_train": len(train),
        "n_test": len(test),
        "train_start": str(train.index.min().date()),
        "train_end": str(train.index.max().date()),
        "test_start": str(test.index.min().date()),
        "test_end": str(test.index.max().date()),
        "training_99th_percentile_cap": cap,
        "closed_rule": "Saturday or UK holiday/closure list",
        "benchmark": benchmark.to_dict(orient="records"),
        "weekly": weekly.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
