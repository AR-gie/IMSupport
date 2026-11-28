import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
SEED = 42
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


def is_closed(date):
    date = pd.Timestamp(date).normalize()
    return date.dayofweek == 5 or date in UK_HOLIDAY_CLOSURES


def wape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denominator = np.abs(actual).sum()
    return np.abs(actual - forecast).sum() / denominator if denominator else np.nan


def open_mape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = actual > 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask]))


def metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    result = {
        "RMSE": round(mean_squared_error(actual, forecast) ** 0.5, 2),
        "MAE": round(mean_absolute_error(actual, forecast), 2),
        "R2": round(r2_score(actual, forecast), 4),
        "WAPE": round(wape(actual, forecast), 6),
        "Accuracy_WAPE": round(1 - wape(actual, forecast), 6),
        "Open_MAPE": round(open_mape(actual, forecast), 6),
        "Open_Accuracy_MAPE": round(1 - open_mape(actual, forecast), 6),
    }
    return result


def load_series():
    df = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].fillna("").astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.dropna(subset=["InvoiceDate"])
    daily = df.groupby(df["InvoiceDate"].dt.normalize())["Quantity"].sum()
    daily.index = pd.DatetimeIndex(daily.index)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0)
    return daily.astype(float)


def guard(series, index):
    result = pd.Series(series, index=index).clip(lower=0)
    for date in index:
        if is_closed(date):
            result.loc[date] = 0
    return result


def sarima(train, test, order=(1, 1, 1), seasonal=(1, 1, 1, 7)):
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=150)
    forecast = fitted.get_forecast(steps=len(test)).predicted_mean
    forecast.index = test.index
    return guard(forecast, test.index)


def prophet(train, test, cp=0.10, holidays=True):
    frame = pd.DataFrame({"ds": train.index, "y": train.values})
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=cp,
    )
    if holidays:
        model.add_country_holidays(country_name="UK")
    model.fit(frame)
    forecast = model.predict(pd.DataFrame({"ds": test.index}))["yhat"].values
    return guard(forecast, test.index)


def features(series):
    frame = pd.DataFrame({"y": series})
    frame["lag_1"] = frame["y"].shift(1)
    frame["lag_7"] = frame["y"].shift(7)
    frame["lag_14"] = frame["y"].shift(14)
    frame["lag_28"] = frame["y"].shift(28)
    frame["rolling_7"] = frame["y"].rolling(7).mean().shift(1)
    frame["rolling_28"] = frame["y"].rolling(28).mean().shift(1)
    frame["dow"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_closed"] = frame.index.map(is_closed).astype(int)
    frame["level_ratio"] = frame["lag_1"] / frame["rolling_7"].replace(0, np.nan)
    return frame


def extra_trees(train, test, n_estimators=500, min_samples_leaf=2):
    frame = features(pd.concat([train, test]))
    columns = [
        "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_28",
        "dow", "month", "is_closed", "level_ratio",
    ]
    rows = frame.loc[train.index].dropna()
    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(rows[columns], rows["y"])
    history = train.copy()
    predictions = []
    for date in test.index:
        full = pd.concat([history, pd.Series(index=pd.DatetimeIndex([date]), dtype=float)])
        row = features(full).loc[[date]]
        if row[columns].isna().any(axis=None):
            value = history.iloc[-7:].mean()
        else:
            value = model.predict(row[columns])[0]
        predictions.append(max(float(value), 0))
        history.loc[date] = predictions[-1]
    return guard(predictions, test.index)


def direct_extra_trees(train, test, horizon=7):
    frame = pd.concat([train, test])
    rows = features(frame)
    columns = [
        "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_28",
        "dow", "month", "is_closed", "level_ratio",
    ]
    model = ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1,
    )
    train_rows = rows.loc[train.index].dropna()
    model.fit(train_rows[columns], train_rows["y"])
    result = model.predict(rows.loc[test.index, columns].ffill().fillna(0))
    return guard(result, test.index)


def run_sarima_tuning(full_train, validation_actual):
    split = len(full_train) - len(validation_actual)
    fit = full_train.iloc[:split]
    cap = fit.quantile(0.99)
    fit = fit.clip(upper=cap)
    validation_actual_capped = validation_actual.clip(upper=cap)

    candidates = []
    for order in [(0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1), (1, 1, 2)]:
        for seasonal in [(0, 1, 1, 7), (1, 1, 0, 7), (1, 1, 1, 7)]:
            try:
                forecast = sarima(fit, validation_actual_capped, order, seasonal)
                candidates.append({
                    "order": str(order),
                    "seasonal": str(seasonal),
                    **metrics(validation_actual_capped, forecast),
                })
            except Exception as exc:
                candidates.append({
                    "order": str(order),
                    "seasonal": str(seasonal),
                    "error": str(exc),
                })
    frame = pd.DataFrame(candidates)
    good = frame.dropna(subset=["WAPE"]).sort_values("WAPE")
    good.to_csv(OUTPUT_DIR / "sarima_tuning.csv", index=False)
    winner = good.iloc[0]
    return eval(winner["order"]), eval(winner["seasonal"]), good


def run_prophet_tuning(full_train, validation_actual):
    split = len(full_train) - len(validation_actual)
    fit = full_train.iloc[:split]
    cap = fit.quantile(0.99)
    fit = fit.clip(upper=cap)
    validation_actual_capped = validation_actual.clip(upper=cap)
    rows = []
    for cp in [0.03, 0.10, 0.30, 0.50]:
        for holidays in [False, True]:
            forecast = prophet(fit, validation_actual_capped, cp=cp, holidays=holidays)
            rows.append({
                "changepoint_prior_scale": cp,
                "UK_holidays": holidays,
                **metrics(validation_actual_capped, forecast),
            })
    frame = pd.DataFrame(rows).sort_values("WAPE")
    frame.to_csv(OUTPUT_DIR / "prophet_tuning.csv", index=False)
    winner = frame.iloc[0]
    return float(winner["changepoint_prior_scale"]), bool(winner["UK_holidays"]), frame


def walk_forward(series):
    split = int(len(series) * 0.70)
    train_full = series.iloc[:split]
    test_full = series.iloc[split:]

    # Tuning uses only a 56-day validation slice before the test horizon.
    validation_actual = train_full.iloc[-56:]
    validation_fit = train_full.iloc[:-56]
    sarima_order, sarima_seasonal, sarima_tuning = run_sarima_tuning(train_full, validation_actual)
    prophet_cp, prophet_holidays, prophet_tuning = run_prophet_tuning(train_full, validation_actual)

    origins = list(range(split, len(series), 30))
    model_names = [
        "Naive", "SARIMA", "Prophet", "Extra Trees", "Direct Extra Trees",
        "Equal Ensemble", "Rolling Inverse-WAPE Ensemble",
    ]
    records = {name: [] for name in model_names}
    forecasts = {name: [] for name in model_names}
    actuals = []
    dates = []
    cumulative_actual = []
    cumulative_forecasts = {name: [] for name in ["SARIMA", "Prophet", "Extra Trees"]}

    for origin in origins:
        horizon = min(30, len(series) - origin)
        train = series.iloc[:origin]
        test = series.iloc[origin:origin + horizon]
        cap = train.quantile(0.99)
        train = train.clip(upper=cap)
        test = test.clip(upper=cap)

        candidate_forecasts = {
            "Naive": guard(train.iloc[-1], test.index),
            "SARIMA": sarima(train, test, sarima_order, sarima_seasonal),
            "Prophet": prophet(train, test, cp=prophet_cp, holidays=prophet_holidays),
            "Extra Trees": extra_trees(train, test),
            "Direct Extra Trees": direct_extra_trees(train, test),
        }
        candidate_forecasts["Equal Ensemble"] = pd.Series(
            (
                candidate_forecasts["SARIMA"].values
                + candidate_forecasts["Prophet"].values
                + candidate_forecasts["Extra Trees"].values
            ) / 3,
            index=test.index,
        )

        if cumulative_actual:
            inverse_errors = {}
            for name in ["SARIMA", "Prophet", "Extra Trees"]:
                prior_error = wape(
                    np.asarray(cumulative_actual),
                    np.asarray(cumulative_forecasts[name]),
                )
                inverse_errors[name] = 1 / max(prior_error, 1e-6)
            weight_total = sum(inverse_errors.values())
            weights = {name: value / weight_total for name, value in inverse_errors.items()}
        else:
            weights = {"SARIMA": 1 / 3, "Prophet": 1 / 3, "Extra Trees": 1 / 3}

        candidate_forecasts["Rolling Inverse-WAPE Ensemble"] = pd.Series(
            sum(
                weights[name] * candidate_forecasts[name].values
                for name in ["SARIMA", "Prophet", "Extra Trees"]
            ),
            index=test.index,
        )

        actuals.extend(test.values)
        dates.extend(test.index)
        for name, forecast in candidate_forecasts.items():
            forecasts[name].extend(forecast.values)
            records[name].append({
                "origin": str(test.index[0].date()),
                **metrics(test, forecast),
            })
        cumulative_actual.extend(test.values)
        for name in ["SARIMA", "Prophet", "Extra Trees"]:
            cumulative_forecasts[name].extend(candidate_forecasts[name].values)

    actual = np.asarray(actuals)
    benchmark_rows = []
    for name in forecasts:
        forecast = np.asarray(forecasts[name])
        benchmark_rows.append({"Model": name, **metrics(actual, forecast)})
    benchmark = pd.DataFrame(benchmark_rows).sort_values("WAPE")
    benchmark.to_csv(OUTPUT_DIR / "walk_forward_benchmark.csv", index=False)

    forecast_frame = pd.DataFrame({"Date": dates, "Actual": actual})
    for name, values in forecasts.items():
        forecast_frame[name] = values
    forecast_frame.to_csv(OUTPUT_DIR / "walk_forward_forecasts.csv", index=False)

    all_origin_rows = []
    for name, rows in records.items():
        for row in rows:
            all_origin_rows.append({"Model": name, **row})
    pd.DataFrame(all_origin_rows).to_csv(OUTPUT_DIR / "walk_forward_origins.csv", index=False)

    summary = {
        "experiment": "More isolated experiments",
        "seed": SEED,
        "walk_forward": "expanding window, 30-day horizons",
        "origins": [str(series.index[o].date()) for o in origins],
        "sarima_tuning_winner": {
            "order": str(sarima_order),
            "seasonal": str(sarima_seasonal),
        },
        "prophet_tuning_winner": {
            "changepoint_prior_scale": prophet_cp,
            "UK_holidays": prophet_holidays,
        },
        "benchmark": benchmark.to_dict(orient="records"),
        "sarima_tuning_top5": sarima_tuning.head(5).to_dict(orient="records"),
        "prophet_tuning": prophet_tuning.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "more_experiments_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def walk_forward_7_day(series):
    split = int(len(series) * 0.70)
    names = ["Naive", "SARIMA", "Prophet", "Extra Trees", "Direct Extra Trees"]
    records = {name: [] for name in names}
    forecasts = {name: [] for name in names}
    actuals = []
    dates = []
    origins = list(range(split, len(series), 7))

    for origin in origins:
        horizon = min(7, len(series) - origin)
        train = series.iloc[:origin]
        test = series.iloc[origin:origin + horizon]
        cap = train.quantile(0.99)
        train = train.clip(upper=cap)
        test = test.clip(upper=cap)

        candidate_forecasts = {
            "Naive": guard(train.iloc[-1], test.index),
            "SARIMA": sarima(train, test, (1, 1, 1), (1, 1, 1, 7)),
            "Prophet": prophet(train, test, cp=0.03, holidays=True),
            "Extra Trees": extra_trees(train, test),
            "Direct Extra Trees": direct_extra_trees(train, test),
        }

        actuals.extend(test.values)
        dates.extend(test.index)
        for name, forecast in candidate_forecasts.items():
            forecasts[name].extend(forecast.values)
            records[name].append({
                "origin": str(test.index[0].date()),
                **metrics(test, forecast),
            })

    actual = np.asarray(actuals)
    benchmark_rows = []
    for name in forecasts:
        benchmark_rows.append({"Model": name, **metrics(actual, np.asarray(forecasts[name]))})
    benchmark = pd.DataFrame(benchmark_rows).sort_values("WAPE")
    benchmark.to_csv(OUTPUT_DIR / "walk_forward_7_day_benchmark.csv", index=False)

    forecast_frame = pd.DataFrame({"Date": dates, "Actual": actual})
    for name, values in forecasts.items():
        forecast_frame[name] = values
    forecast_frame.to_csv(OUTPUT_DIR / "walk_forward_7_day_forecasts.csv", index=False)

    origin_rows = []
    for name, rows in records.items():
        for row in rows:
            origin_rows.append({"Model": name, **row})
    pd.DataFrame(origin_rows).to_csv(OUTPUT_DIR / "walk_forward_7_day_origins.csv", index=False)

    summary = {
        "experiment": "7-day expanding walk-forward",
        "horizon_days": 7,
        "origins": [str(series.index[o].date()) for o in origins],
        "sarima_order": "(1,1,1)(1,1,1,7)",
        "prophet_changepoint_prior_scale": 0.03,
        "prophet_UK_holidays": True,
        "benchmark": benchmark.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "walk_forward_7_day_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    series = load_series()
    walk_forward(series)
    walk_forward_7_day(series)
