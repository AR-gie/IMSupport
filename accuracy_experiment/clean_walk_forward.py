import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Online Retail.xlsx"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
INITIAL_TRAIN_DAYS = 187


def load_daily_series():
    df = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].fillna("").astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.dropna(subset=["InvoiceDate"])
    daily = df.groupby(df["InvoiceDate"].dt.normalize())["Quantity"].sum()
    daily.index = pd.DatetimeIndex(daily.index)
    return daily.reindex(
        pd.date_range(daily.index.min(), daily.index.max(), freq="D"),
        fill_value=0,
    ).astype(float)


def wape(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.abs(actual).sum()
    return np.abs(actual - prediction).sum() / denominator if denominator else np.nan


def metric_row(actual, prediction, train):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    open_mask = actual > 0
    scale = np.abs(np.asarray(train)[7:] - np.asarray(train)[:-7]).mean()
    return {
        "RMSE": round(mean_squared_error(actual, prediction) ** 0.5, 2),
        "MAE": round(mean_absolute_error(actual, prediction), 2),
        "R2": round(r2_score(actual, prediction), 4),
        "WAPE": round(wape(actual, prediction), 6),
        "Positive_actual_day_WAPE": round(wape(actual[open_mask], prediction[open_mask]), 6),
        "MAPE_nonzero_actual_days": round(
            np.mean(np.abs((actual[open_mask] - prediction[open_mask]) / actual[open_mask])),
            6,
        ),
        "MASE_7": round(mean_absolute_error(actual, prediction) / scale, 6)
        if scale > 0 else None,
    }


def enforce_saturdays(values, dates):
    result = pd.Series(np.maximum(np.asarray(values, dtype=float), 0), index=dates)
    result.loc[dates.dayofweek == 5] = 0.0
    return result


def sarima_forecast(train, dates):
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=150)
    values = fitted.get_forecast(steps=len(dates)).predicted_mean.to_numpy()
    return enforce_saturdays(values, dates)


def prophet_forecast(train, dates):
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.10,
    )
    model.add_country_holidays(country_name="UK")
    model.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    values = model.predict(pd.DataFrame({"ds": dates}))["yhat"].to_numpy()
    return enforce_saturdays(values, dates)


def seasonal_naive(train, dates):
    values = np.resize(train.iloc[-7:].to_numpy(), len(dates))
    return enforce_saturdays(values, dates)


def extra_trees_forecast(train, dates):
    frame = pd.DataFrame({"y": train})
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["mean_7"] = frame["y"].rolling(7).mean().shift(1)
    frame["mean_28"] = frame["y"].rolling(28).mean().shift(1)
    frame["std_7"] = frame["y"].rolling(7).std(ddof=0).shift(1)
    frame["dow"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_saturday"] = (frame.index.dayofweek == 5).astype(int)
    columns = [
        "lag_1", "lag_7", "lag_14", "lag_28", "mean_7",
        "mean_28", "std_7", "dow", "month", "is_saturday",
    ]
    fit = frame.dropna()
    model = ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(fit[columns], fit["y"])
    history = train.copy()
    predictions = []
    for date in dates:
        row = {
            "lag_1": history.iloc[-1],
            "lag_7": history.iloc[-7],
            "lag_14": history.iloc[-14],
            "lag_28": history.iloc[-28],
            "mean_7": history.iloc[-7:].mean(),
            "mean_28": history.iloc[-28:].mean(),
            "std_7": history.iloc[-7:].std(ddof=0),
            "dow": date.dayofweek,
            "month": date.month,
            "is_saturday": int(date.dayofweek == 5),
        }
        prediction = max(float(model.predict(pd.DataFrame([row], columns=columns))[0]), 0)
        if date.dayofweek == 5:
            prediction = 0.0
        predictions.append(prediction)
        history.loc[date] = prediction
    return pd.Series(predictions, index=dates)


def evaluate_horizon(series, horizon, step):
    origins = list(range(INITIAL_TRAIN_DAYS, len(series) - horizon + 1, step))
    names = ["Seasonal Naive", "SARIMA", "Prophet", "Extra Trees (recursive)"]
    actual_parts = []
    forecast_parts = {name: [] for name in names}
    origin_rows = []
    dates_all = []

    for origin in origins:
        train = series.iloc[:origin]
        actual = series.iloc[origin:origin + horizon]
        cap = float(train.quantile(0.99))
        capped_train = train.clip(upper=cap)
        predictions = {
            "Seasonal Naive": seasonal_naive(train, actual.index),
            "SARIMA": sarima_forecast(train, actual.index),
            "Prophet": prophet_forecast(capped_train, actual.index),
            "Extra Trees (recursive)": extra_trees_forecast(capped_train, actual.index),
        }
        actual_parts.append(actual)
        dates_all.extend(actual.index)
        for name, prediction in predictions.items():
            forecast_parts[name].extend(prediction.to_numpy())
            origin_rows.append({
                "Horizon_days": horizon,
                "Origin": str(actual.index[0].date()),
                "Train_days": len(train),
                "Model": name,
                **metric_row(actual, prediction, train),
            })

    combined_actual = pd.concat(actual_parts)
    aggregate_rows = []
    for name in names:
        values = np.asarray(forecast_parts[name])
        aggregate_rows.append({
            "Horizon_days": horizon,
            "Model": name,
            **metric_row(combined_actual, values, series.iloc[:INITIAL_TRAIN_DAYS]),
        })

    forecasts = pd.DataFrame({
        "Actual_uncapped": combined_actual.to_numpy(),
        **{name: values for name, values in forecast_parts.items()},
    }, index=pd.DatetimeIndex(dates_all))
    forecasts.index.name = "Date"
    return aggregate_rows, origin_rows, forecasts, origins


def main():
    series = load_daily_series()
    all_aggregate = []
    all_origins = []
    forecast_frames = []
    details = {}

    for horizon, step in [(7, 7), (30, 30)]:
        aggregate, origins, forecasts, origin_indices = evaluate_horizon(series, horizon, step)
        all_aggregate.extend(aggregate)
        all_origins.extend(origins)
        forecasts["Horizon_days"] = horizon
        forecast_frames.append(forecasts)
        details[str(horizon)] = {
            "horizon_days": horizon,
            "step_days": step,
            "initial_training_days": INITIAL_TRAIN_DAYS,
            "origins": [str(series.index[i].date()) for i in origin_indices],
            "results": aggregate,
        }

    pd.DataFrame(all_aggregate).to_csv(
        OUTPUT_DIR / "clean_walk_forward_summary.csv",
        index=False,
    )
    pd.DataFrame(all_origins).to_csv(
        OUTPUT_DIR / "clean_walk_forward_origins.csv",
        index=False,
    )
    pd.concat(forecast_frames).to_csv(
        OUTPUT_DIR / "clean_walk_forward_forecasts.csv",
    )
    (OUTPUT_DIR / "clean_walk_forward_summary.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )
    print(pd.DataFrame(all_aggregate).to_string(index=False))


if __name__ == "__main__":
    main()
