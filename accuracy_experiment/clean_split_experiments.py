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
SPLITS = (0.50, 0.70, 0.80)
MODEL_NAMES = (
    "Naive",
    "Seasonal Naive",
    "SARIMA (raw train)",
    "SARIMA (capped train)",
    "Prophet",
    "Extra Trees (recursive)",
)
FEATURES = (
    "lag_1", "lag_7", "lag_14", "lag_28", "mean_7", "mean_28",
    "std_7", "dow", "month", "is_saturday",
)


def load_daily_series():
    df = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].fillna("").astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.dropna(subset=["InvoiceDate"])
    daily = df.groupby(df["InvoiceDate"].dt.normalize())["Quantity"].sum()
    daily.index = pd.DatetimeIndex(daily.index)
    index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(index, fill_value=0.0).astype(float)


def wape(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.abs(actual).sum()
    return np.abs(actual - prediction).sum() / denominator if denominator else np.nan


def mase(actual, prediction, train):
    scale = np.abs(np.asarray(train)[7:] - np.asarray(train)[:-7]).mean()
    if not np.isfinite(scale) or scale == 0:
        return np.nan
    return mean_absolute_error(actual, prediction) / scale


def score(actual, prediction, train):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    open_mask = actual > 0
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
        "MASE_7": round(mase(actual, prediction, train), 6),
        "Open_days": int(open_mask.sum()),
        "Zero_actual_days": int((~open_mask).sum()),
    }


def force_observed_closed_saturdays(prediction, index):
    result = pd.Series(np.maximum(np.asarray(prediction, dtype=float), 0.0), index=index)
    result.loc[index.dayofweek == 5] = 0.0
    return result


def naive(train, test):
    return force_observed_closed_saturdays(
        np.repeat(float(train.iloc[-1]), len(test)),
        test.index,
    )


def seasonal_naive(train, test):
    last_week = train.iloc[-7:].to_numpy()
    values = np.resize(last_week, len(test))
    return force_observed_closed_saturdays(values, test.index)


def sarima_forecast(train, test):
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=150)
    values = fitted.get_forecast(steps=len(test)).predicted_mean.to_numpy()
    return force_observed_closed_saturdays(values, test.index)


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
    values = model.predict(pd.DataFrame({"ds": test.index}))["yhat"].to_numpy()
    return force_observed_closed_saturdays(values, test.index)


def feature_frame(history, dates):
    y = history.astype(float)
    rows = []
    for date in dates:
        rows.append({
            "lag_1": y.iloc[-1],
            "lag_7": y.iloc[-7],
            "lag_14": y.iloc[-14],
            "lag_28": y.iloc[-28],
            "mean_7": y.iloc[-7:].mean(),
            "mean_28": y.iloc[-28:].mean(),
            "std_7": y.iloc[-7:].std(ddof=0),
            "dow": date.dayofweek,
            "month": date.month,
            "is_saturday": int(date.dayofweek == 5),
        })
    return pd.DataFrame(rows, index=dates, columns=FEATURES)


def extra_trees_forecast(train, test):
    frame = pd.DataFrame({"y": train})
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["mean_7"] = frame["y"].rolling(7).mean().shift(1)
    frame["mean_28"] = frame["y"].rolling(28).mean().shift(1)
    frame["std_7"] = frame["y"].rolling(7).std(ddof=0).shift(1)
    frame["dow"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_saturday"] = (frame.index.dayofweek == 5).astype(int)
    fit = frame.dropna()

    model = ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(fit[list(FEATURES)], fit["y"])

    history = train.copy()
    predictions = []
    for date in test.index:
        row = feature_frame(history, [date])
        prediction = float(model.predict(row)[0])
        prediction = max(prediction, 0.0)
        if date.dayofweek == 5:
            prediction = 0.0
        predictions.append(prediction)
        history.loc[date] = prediction
    return pd.Series(predictions, index=test.index)


def evaluate_split(series, train_share):
    cut = int(len(series) * train_share)
    train_raw = series.iloc[:cut].copy()
    actual = series.iloc[cut:].copy()
    cap = float(train_raw.quantile(0.99))
    train_capped = train_raw.clip(upper=cap)

    forecast_map = {
        "Naive": naive(train_raw, actual),
        "Seasonal Naive": seasonal_naive(train_raw, actual),
        "SARIMA (raw train)": sarima_forecast(train_raw, actual),
        "SARIMA (capped train)": sarima_forecast(train_capped, actual),
        "Prophet": prophet_forecast(train_capped, actual),
        "Extra Trees (recursive)": extra_trees_forecast(train_capped, actual),
    }

    rows = []
    without_final_day = actual.index != actual.index[-1]
    for model_name in MODEL_NAMES:
        forecast = forecast_map[model_name]
        rows.append({
            "Train_share": train_share,
            "Train_days": len(train_raw),
            "Test_days": len(actual),
            "Train_start": str(train_raw.index.min().date()),
            "Train_end": str(train_raw.index.max().date()),
            "Test_start": str(actual.index.min().date()),
            "Test_end": str(actual.index.max().date()),
            "Training_cap": round(cap, 2),
            "Model": model_name,
            **score(actual, forecast_map[model_name], train_raw),
            "Final_test_date": str(actual.index[-1].date()),
            "WAPE_without_final_test_day": round(
                wape(actual.loc[without_final_day], forecast.loc[without_final_day]),
                6,
            ),
        })
    detail = pd.DataFrame({
        "Actual_uncapped": actual,
        **forecast_map,
    }, index=actual.index)
    return rows, detail


def main():
    series = load_daily_series()
    all_rows = []
    detail_frames = []
    for train_share in SPLITS:
        rows, detail = evaluate_split(series, train_share)
        all_rows.extend(rows)
        detail["Train_share"] = train_share
        detail_frames.append(detail)

    results = pd.DataFrame(all_rows)
    results = results.sort_values(["Train_share", "WAPE"])
    results.to_csv(OUTPUT_DIR / "clean_split_results.csv", index=False)
    pd.concat(detail_frames, axis=0).to_csv(
        OUTPUT_DIR / "clean_split_forecasts.csv",
        index_label="Date",
    )

    summary = {
        "experiment": "Clean chronological split and training-only cap comparison",
        "seed": SEED,
        "n_days": len(series),
        "splits": list(SPLITS),
        "evaluation": "uncapped actuals; no test outcomes used in model fitting",
        "closed_day_rule": "Saturdays only, based on the observed series",
        "results": results.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "clean_split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
