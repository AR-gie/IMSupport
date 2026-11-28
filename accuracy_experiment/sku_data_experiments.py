import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Online Retail.xlsx"
OUTPUT_DIR = ROOT / "sku_experiment_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
TRAIN_SHARE = 0.70
TOP_K_VALUES = (50, 100, 200)
PAIR_WINDOW = pd.Timedelta(hours=1)
NUMERIC_FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28", "mean_7", "mean_28",
    "std_7", "month", "is_saturday",
]


def load_transactions():
    df = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.drop_duplicates().dropna(subset=["InvoiceDate", "StockCode"])
    df = df[(df["UnitPrice"] > 0) & df["Quantity"].notna()].copy()
    df["Date"] = df["InvoiceDate"].dt.normalize()
    return df


def match_quick_cancellations(transactions):
    sales = transactions[
        ~transactions["InvoiceNo"].fillna("").str.startswith("C")
        & (transactions["Quantity"] > 0)
    ].copy()
    cancellations = transactions[
        transactions["InvoiceNo"].fillna("").str.startswith("C")
        & (transactions["Quantity"] < 0)
        & transactions["CustomerID"].notna()
    ].copy()
    sales["sale_id"] = np.arange(len(sales))
    cancellations["cancel_id"] = np.arange(len(cancellations))
    sales["abs_qty"] = sales["Quantity"]
    cancellations["abs_qty"] = cancellations["Quantity"].abs()
    keys = ["CustomerID", "StockCode", "UnitPrice", "abs_qty"]

    candidates = cancellations[
        ["cancel_id", "InvoiceNo", "InvoiceDate", *keys]
    ].merge(
        sales[["sale_id", "InvoiceNo", "InvoiceDate", *keys]],
        on=keys,
        suffixes=("_cancel", "_sale"),
    )
    candidates["lag"] = candidates["InvoiceDate_cancel"] - candidates["InvoiceDate_sale"]
    candidates = candidates[
        (candidates["lag"] >= pd.Timedelta(0))
        & (candidates["lag"] <= PAIR_WINDOW)
    ].sort_values(["lag", "cancel_id", "sale_id"])

    used_sales = set()
    used_cancellations = set()
    matched = []
    for row in candidates.itertuples(index=False):
        if row.sale_id in used_sales or row.cancel_id in used_cancellations:
            continue
        used_sales.add(row.sale_id)
        used_cancellations.add(row.cancel_id)
        matched.append({
            "sale_id": row.sale_id,
            "cancel_id": row.cancel_id,
            "sale_invoice": row.InvoiceNo_sale,
            "cancel_invoice": row.InvoiceNo_cancel,
            "StockCode": row.StockCode,
            "Quantity": row.abs_qty,
            "CustomerID": row.CustomerID,
            "sale_time": row.InvoiceDate_sale,
            "cancel_time": row.InvoiceDate_cancel,
            "minutes_to_cancel": row.lag.total_seconds() / 60,
        })

    matched_sales = {row["sale_id"] for row in matched}
    sales["is_quick_cancelled"] = sales["sale_id"].isin(matched_sales)
    corrected = sales.loc[~sales["is_quick_cancelled"]].copy()
    match_frame = pd.DataFrame(matched)
    return sales, corrected, match_frame


def daily_total(sales, dates):
    values = sales.groupby("Date")["Quantity"].sum()
    return values.reindex(dates, fill_value=0.0).astype(float)


def daily_sku(sales, dates):
    values = sales.pivot_table(
        index="Date",
        columns="StockCode",
        values="Quantity",
        aggfunc="sum",
        fill_value=0.0,
    )
    return values.reindex(dates, fill_value=0.0).astype(float)


def wape(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.abs(actual).sum()
    return np.abs(actual - prediction).sum() / denominator if denominator else np.nan


def metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return {
        "RMSE": round(float(np.mean((actual - prediction) ** 2) ** 0.5), 2),
        "MAE": round(float(np.mean(np.abs(actual - prediction))), 2),
        "WAPE": round(float(wape(actual, prediction)), 6),
        "WAPE_accuracy": round(float(1 - wape(actual, prediction)), 6),
    }


def enforce_saturday_zero(values, dates):
    result = pd.Series(np.maximum(np.asarray(values, dtype=float), 0.0), index=dates)
    result.loc[dates.dayofweek == 5] = 0.0
    return result


def seasonal_naive(train, dates):
    return enforce_saturday_zero(np.resize(train.iloc[-7:].to_numpy(), len(dates)), dates)


def sarima_forecast(train, dates):
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit = model.fit(disp=False, maxiter=150)
    forecast = fit.get_forecast(steps=len(dates)).predicted_mean.to_numpy()
    return enforce_saturday_zero(forecast, dates)


def prophet_forecast(train, dates):
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.10,
    )
    model.add_country_holidays(country_name="UK")
    model.fit(pd.DataFrame({"ds": train.index, "y": train.values}))
    forecast = model.predict(pd.DataFrame({"ds": dates}))["yhat"].to_numpy()
    return enforce_saturday_zero(forecast, dates)


def sku_features(history, skus, dates):
    records = []
    for date in dates:
        for sku in skus:
            values = history[sku]
            records.append({
                "StockCode": str(sku),
                "lag_1": values.iloc[-1],
                "lag_7": values.iloc[-7],
                "lag_14": values.iloc[-14],
                "lag_28": values.iloc[-28],
                "mean_7": values.iloc[-7:].mean(),
                "mean_28": values.iloc[-28:].mean(),
                "std_7": values.iloc[-7:].std(ddof=0),
                "dow": date.dayofweek,
                "month": date.month,
                "is_saturday": int(date.dayofweek == 5),
            })
    return pd.DataFrame(records)


def pooled_sku_model(train_matrix, test_dates, top_codes, n_estimators=300):
    records = []
    for sku in top_codes:
        values = train_matrix[sku]
        for i in range(28, len(values)):
            records.append({
                "StockCode": str(sku),
                "lag_1": values.iloc[i - 1],
                "lag_7": values.iloc[i - 7],
                "lag_14": values.iloc[i - 14],
                "lag_28": values.iloc[i - 28],
                "mean_7": values.iloc[i - 7:i].mean(),
                "mean_28": values.iloc[i - 28:i].mean(),
                "std_7": values.iloc[i - 7:i].std(ddof=0),
                "dow": values.index[i].dayofweek,
                "month": values.index[i].month,
                "is_saturday": int(values.index[i].dayofweek == 5),
                "target": values.iloc[i],
            })
    train_frame = pd.DataFrame(records)

    transformer = ColumnTransformer([
        ("sku", OneHotEncoder(handle_unknown="ignore"), ["StockCode"]),
        ("dow", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
        ("numeric", "passthrough", NUMERIC_FEATURES),
    ])
    model = make_pipeline(
        transformer,
        ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=SEED,
            n_jobs=-1,
        ),
    )
    model.fit(
        train_frame[["StockCode", "dow", *NUMERIC_FEATURES]],
        train_frame["target"],
    )

    history = train_matrix[top_codes].copy()
    predictions = pd.DataFrame(0.0, index=test_dates, columns=top_codes)
    for date in test_dates:
        x = sku_features(history, top_codes, [date])
        values = np.maximum(
            model.predict(x[["StockCode", "dow", *NUMERIC_FEATURES]]),
            0.0,
        )
        if date.dayofweek == 5:
            values[:] = 0.0
        predictions.loc[date, top_codes] = values
        history.loc[date, top_codes] = values
    return predictions


def run_sku_walk_forward(corrected_sales, corrected_sku, dates):
    corrected_total = daily_total(corrected_sales, dates)
    origins = list(range(187, len(dates) - 30 + 1, 60))
    model_names = [
        "Whole-series SARIMA",
        "Whole-series Prophet",
        "SKU top 200 seasonal naive + tail SARIMA",
    ]
    actual_parts = []
    predictions = {name: [] for name in model_names}
    fold_rows = []

    for origin in origins:
        train_dates = dates[:origin]
        test_dates = dates[origin:origin + 30]
        actual = corrected_total.loc[test_dates]
        train_total = corrected_total.loc[train_dates]
        train_matrix = corrected_sku.loc[train_dates]
        test_matrix = corrected_sku.loc[test_dates]

        fold_predictions = {
            "Whole-series SARIMA": sarima_forecast(train_total, test_dates),
            "Whole-series Prophet": prophet_forecast(train_total, test_dates),
        }
        top_k = 200
        top_codes = train_matrix.sum().sort_values(ascending=False).head(top_k).index.tolist()
        top_train = train_matrix[top_codes].sum(axis=1)
        tail_train = train_total - top_train
        last_week = train_matrix[top_codes].iloc[-7:].to_numpy()
        sku_prediction = pd.DataFrame(
            np.tile(last_week, (int(np.ceil(len(test_dates) / 7)), 1))[:len(test_dates)],
            index=test_dates,
            columns=top_codes,
        )
        sku_prediction.loc[test_dates.dayofweek == 5, :] = 0.0
        tail_prediction = sarima_forecast(tail_train, test_dates)
        fold_predictions["SKU top 200 seasonal naive + tail SARIMA"] = enforce_saturday_zero(
            sku_prediction.sum(axis=1).to_numpy() + tail_prediction.to_numpy(),
            test_dates,
        )

        actual_parts.append(actual)
        for name, prediction in fold_predictions.items():
            predictions[name].extend(prediction.to_numpy())
            fold_rows.append({
                "Origin": str(test_dates[0].date()),
                "Train_days": len(train_dates),
                "Model": name,
                "Top_training_SKU_share": (
                    round(
                        float(
                            train_matrix[
                                train_matrix.sum().sort_values(ascending=False)
                                .head(int(name.split()[2])).index
                            ].sum().sum() / train_total.sum()
                        ),
                        6,
                    ) if name.startswith("SKU") else None
                ),
                **metrics(actual, prediction),
            })

    actual_all = pd.concat(actual_parts)
    aggregate_rows = []
    for name in model_names:
        aggregate_rows.append({
            "Horizon_days": 30,
            "Model": name,
            **metrics(actual_all, predictions[name]),
        })
    pd.DataFrame(aggregate_rows).to_csv(
        OUTPUT_DIR / "sku_walk_forward_summary.csv",
        index=False,
    )
    pd.DataFrame(fold_rows).to_csv(
        OUTPUT_DIR / "sku_walk_forward_origins.csv",
        index=False,
    )
    return {
        "origins": [str(dates[i].date()) for i in origins],
        "top_k": 200,
        "SKU_method": "last-week same-weekday repeat, with SARIMA tail",
        "selection_note": (
            "Top-K=200 was selected in the preliminary 70/30 experiment. Three non-overlapping "
            "60-day-spaced origins are used to keep this validation tractable; it is diagnostic, "
            "not a final independent holdout."
        ),
        "results": aggregate_rows,
        "folds": fold_rows,
    }


def run():
    transactions = load_transactions()
    all_sales, corrected_sales, matched = match_quick_cancellations(transactions)
    dates = pd.date_range(
        transactions["Date"].min(),
        transactions["Date"].max(),
        freq="D",
    )
    split = int(len(dates) * TRAIN_SHARE)
    train_dates, test_dates = dates[:split], dates[split:]
    gross_total = daily_total(all_sales, dates)
    corrected_total = daily_total(corrected_sales, dates)
    gross_sku = daily_sku(all_sales, dates)
    corrected_sku = daily_sku(corrected_sales, dates)

    match_path = OUTPUT_DIR / "matched_quick_cancellations.csv"
    matched.to_csv(match_path, index=False)
    cancellation_summary = {
        "sale_lines_before_matching": int(len(all_sales)),
        "sale_lines_removed": int(all_sales["is_quick_cancelled"].sum()),
        "unique_cancellations_matched": int(matched["cancel_id"].nunique()) if len(matched) else 0,
        "matched_units_removed": float(matched["Quantity"].sum()) if len(matched) else 0.0,
        "match_rule": (
            "Exact customer, StockCode, unit price and quantity; cancellation within one hour "
            "after an earlier sale; one-to-one line matching."
        ),
    }

    data_rows = []
    for label, series in [
        ("Gross positive invoices", gross_total),
        ("Excluding quick matched cancellations", corrected_total),
    ]:
        data_rows.append({
            "Target": label,
            "Total_units": float(series.sum()),
            "Max_daily_units": float(series.max()),
            "Max_date": str(series.idxmax().date()),
            "Zero_days": int((series == 0).sum()),
            "Dec_9_units": float(series.loc[pd.Timestamp("2011-12-09")]),
            "Jan_18_units": float(series.loc[pd.Timestamp("2011-01-18")]),
        })
    pd.DataFrame(data_rows).to_csv(OUTPUT_DIR / "data_correction_summary.csv", index=False)

    result_rows = []
    prediction_rows = []
    for target_name, sku_matrix in [
        ("gross", gross_sku),
        ("cancellation_adjusted", corrected_sku),
    ]:
        total = gross_total if target_name == "gross" else corrected_total
        train_total = total.loc[train_dates]
        actual = total.loc[test_dates]
        full_predictions = {
            "Whole-series SARIMA": sarima_forecast(train_total, test_dates),
            "Whole-series Prophet": prophet_forecast(train_total, test_dates),
            "Whole-series Seasonal Naive": seasonal_naive(train_total, test_dates),
        }
        for model_name, forecast in full_predictions.items():
            result_rows.append({
                "Target": target_name,
                "Model": model_name,
                "Top_K": None,
                **metrics(actual, forecast),
            })
            prediction_rows.append(pd.DataFrame({
                "Date": test_dates,
                "Target": target_name,
                "Model": model_name,
                "Actual": actual.to_numpy(),
                "Forecast": forecast.to_numpy(),
            }))

        train_matrix = sku_matrix.loc[train_dates]
        for top_k in TOP_K_VALUES:
            top_codes = train_matrix.sum().sort_values(ascending=False).head(top_k).index.tolist()
            top_actual_train = train_matrix[top_codes].sum(axis=1)
            tail_train = train_total - top_actual_train
            test_matrix = sku_matrix.loc[test_dates]
            tail_actual = actual - test_matrix[top_codes].sum(axis=1)
            cap_share = float(top_actual_train.sum() / train_total.sum())
            sku_prediction = pooled_sku_model(train_matrix, test_dates, top_codes)
            sku_total_prediction = sku_prediction.sum(axis=1)
            tail_prediction = sarima_forecast(tail_train, test_dates)
            combined = enforce_saturday_zero(
                sku_total_prediction.to_numpy() + tail_prediction.to_numpy(),
                test_dates,
            )
            result_rows.append({
                "Target": target_name,
                "Model": "Pooled SKU Extra Trees + tail SARIMA",
                "Top_K": top_k,
                "Training_top_SKU_share": round(cap_share, 6),
                "Test_tail_WAPE": round(wape(tail_actual, tail_prediction), 6),
                **metrics(actual, combined),
            })
            prediction_rows.append(pd.DataFrame({
                "Date": test_dates,
                "Target": target_name,
                "Model": "Pooled SKU Extra Trees + tail SARIMA",
                "Top_K": top_k,
                "Actual": actual.to_numpy(),
                "Forecast": combined.to_numpy(),
            }))

    sku_walk_forward = run_sku_walk_forward(corrected_sales, corrected_sku, dates)
    results = pd.DataFrame(result_rows)
    results.to_csv(OUTPUT_DIR / "sku_model_results.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        OUTPUT_DIR / "sku_model_forecasts.csv",
        index=False,
    )
    summary = {
        "experiment": "Transaction correction and SKU-aware pooled forecasts",
        "train_share": TRAIN_SHARE,
        "train_days": len(train_dates),
        "test_days": len(test_dates),
        "train_period": [str(train_dates.min().date()), str(train_dates.max().date())],
        "test_period": [str(test_dates.min().date()), str(test_dates.max().date())],
        "quick_cancellation_matching": cancellation_summary,
        "data_targets": data_rows,
        "model_results": results.astype(object).where(pd.notna(results), None).to_dict(orient="records"),
        "cancellation_adjusted_30_day_walk_forward": sku_walk_forward,
    }
    (OUTPUT_DIR / "sku_experiment_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def run_walk_forward_only():
    transactions = load_transactions()
    _, corrected_sales, matched = match_quick_cancellations(transactions)
    dates = pd.date_range(
        transactions["Date"].min(),
        transactions["Date"].max(),
        freq="D",
    )
    corrected_sku = daily_sku(corrected_sales, dates)
    result = run_sku_walk_forward(corrected_sales, corrected_sku, dates)
    result["target_definition"] = "positive sales excluding exact quick cancellations"
    result["matched_pairs"] = int(matched["cancel_id"].nunique()) if len(matched) else 0
    (OUTPUT_DIR / "sku_walk_forward_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if "--walk-forward-only" in sys.argv:
        run_walk_forward_only()
    else:
        run()
