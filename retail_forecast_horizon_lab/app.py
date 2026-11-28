"""Local Flask interface for isolated forecasting-horizon experiments."""

from __future__ import annotations

import base64
import io
import secrets
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, abort, render_template, request, send_file

from forecasting import auto_select_prior_only, prepare_series, run_backtest


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "retail-daily-sales.csv"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
RESULT_CACHE: dict[str, dict[str, str]] = {}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _format_percent(value: object) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.2%}"


def _format_number(value: object) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):,.2f}"


def _format_summary(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Model": str(row["Model"]),
            "Forecast points": str(row["Forecast points"]),
            "Successful origins": str(row["Successful origins"]),
            "MAE": _format_number(row["MAE"]),
            "RMSE": _format_number(row["RMSE"]),
            "WAPE": _format_percent(row["WAPE"]),
            "WAPE-based accuracy": _format_percent(row["WAPE-based accuracy"]),
            "MAPE": _format_percent(row["MAPE"]),
            "MAPE-based accuracy": _format_percent(row["MAPE-based accuracy"]),
        })
    return rows


def _format_lead_scores(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Model": str(row["Model"]),
            "Forecast lead": str(row["Lead"]),
            "Forecast points": str(row["Forecast points"]),
            "MAE": _format_number(row["MAE"]),
            "WAPE": _format_percent(row["WAPE"]),
            "WAPE-based accuracy": _format_percent(row["WAPE-based accuracy"]),
            "MAPE": _format_percent(row["MAPE"]),
        })
    return rows


def _format_latest(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        formatted: dict[str, str] = {
            "Date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
            "Actual": _format_number(row["Actual"]),
        }
        for model in (
            "Naive",
            "Seasonal Naive",
            "ARIMA",
            "SARIMA",
            "Prophet",
            "Random Forest",
            "Croston SBA",
            "Weekly Profile",
        ):
            if model in row:
                formatted[model] = _format_number(row[model])
        rows.append(formatted)
    return rows


def _format_selection_rows(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Origin": pd.Timestamp(row["Origin"]).strftime("%Y-%m-%d"),
            "Selected model": str(row["Selected model"]),
            "Selection WAPE": _format_percent(row["Selection WAPE"]),
            "Prior origins used": str(row["Prior origins used"]),
            "Holdout WAPE": _format_percent(row["Holdout WAPE"]),
            "Holdout WAPE-based accuracy": _format_percent(
                row["Holdout WAPE-based accuracy"]
            ),
            "Holdout points": str(row["Holdout points"]),
        })
    return rows


def _format_selection_summary(summary: dict[str, object] | None) -> dict[str, str] | None:
    if summary is None:
        return None
    return {
        "Forecast points": str(summary["Forecast points"]),
        "MAE": _format_number(summary["MAE"]),
        "WAPE": _format_percent(summary["WAPE"]),
        "WAPE-based accuracy": _format_percent(summary["WAPE-based accuracy"]),
    }


def _chart_data(latest: pd.DataFrame, by_lead: pd.DataFrame) -> str:
    buffer = io.BytesIO()
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)

    if not latest.empty:
        dates = pd.to_datetime(latest["Date"])
        axes[0].plot(
            dates,
            latest["Actual"],
            marker="o",
            color="black",
            linewidth=2,
            label="Actual",
        )
        for column in latest.columns:
            if column not in {"Date", "Actual"}:
                axes[0].plot(dates, latest[column], marker=".", label=column)
        axes[0].set_title("Most recent rolling-origin forecast")
        axes[0].set_ylabel("Units sold")
        axes[0].legend(ncol=3, fontsize=8)
        axes[0].tick_params(axis="x", rotation=25)

    if not by_lead.empty:
        for model, group in by_lead.groupby("Model", sort=False):
            axes[1].plot(
                group["Lead"],
                group["WAPE"] * 100,
                marker="o",
                label=model,
            )
        axes[1].set_title("WAPE by forecast lead across rolling origins")
        axes[1].set_xlabel("Steps ahead")
        axes[1].set_ylabel("WAPE (%)")
        axes[1].legend(ncol=3, fontsize=8)
        axes[1].grid(alpha=0.25)

    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _read_input(upload: object) -> tuple[pd.DataFrame, str]:
    if upload is not None and getattr(upload, "filename", ""):
        raw = pd.read_csv(upload.stream)
        return raw, Path(upload.filename).name
    return pd.read_csv(DEFAULT_DATA), DEFAULT_DATA.name


def _count_filled_periods(raw: pd.DataFrame, frequency: str, series: pd.Series) -> int:
    valid = raw.copy()
    valid["date"] = pd.to_datetime(valid["date"], errors="coerce")
    valid["units_sold"] = pd.to_numeric(valid["units_sold"], errors="coerce")
    valid = valid.dropna(subset=["date", "units_sold"])
    valid = valid.loc[valid["units_sold"] >= 0]
    if frequency == "daily":
        observed = valid["date"].dt.normalize().nunique()
    elif frequency == "weekly":
        week_starts = valid["date"].dt.to_period("W-SUN").dt.start_time
        inside_range = (week_starts >= series.index[0]) & (week_starts <= series.index[-1])
        observed = week_starts.loc[inside_range].nunique()
    else:
        observed = valid["date"].dt.to_period("M").nunique()
    return max(0, len(series) - int(observed))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def index():
    return render_template(
        "index.html",
        frequency="daily",
        mode="single",
        horizon=7,
        max_origins=5,
    )


@app.post("/run")
def run():
    frequency = request.form.get("frequency", "daily")
    mode = request.form.get("mode", "single")
    if frequency not in {"daily", "weekly", "monthly"}:
        return render_template(
            "index.html",
            error="Choose daily, weekly, or monthly frequency.",
            frequency="daily",
            mode=mode,
            horizon="7",
            max_origins="5",
        ), 400
    if mode not in {"single", "sweep"}:
        return render_template("index.html", error="Choose a single horizon or horizon sweep."), 400

    try:
        max_origins = int(request.form.get("max_origins", "5"))
        if not 1 <= max_origins <= 20:
            raise ValueError("Rolling origins must be between 1 and 20.")
        if mode == "sweep":
            horizon = 30 if frequency == "daily" else 4
        else:
            horizon = int(request.form.get("horizon", "7"))
            maximum = 30 if frequency == "daily" else 4
            if not 1 <= horizon <= maximum:
                unit = {"daily": "days", "weekly": "weeks", "monthly": "months"}[frequency]
                raise ValueError(f"{frequency.title()} horizon must be from 1 to {maximum} {unit}.")

        raw, source_name = _read_input(request.files.get("data_file"))
        series = prepare_series(raw, frequency)
        result = run_backtest(
            series,
            horizon=horizon,
            frequency=frequency,
            max_origins=max_origins,
        )
    except (ValueError, OSError, UnicodeDecodeError, RuntimeError) as exc:
        return render_template(
            "index.html",
            error=str(exc),
            frequency=frequency,
            mode=mode,
            horizon=request.form.get("horizon", "7"),
            max_origins=request.form.get("max_origins", "5"),
        ), 400

    summary = result["summary"]
    by_lead = result["by_lead"]
    forecasts = result["forecasts"]
    latest = result["latest_forecast"]
    selection = auto_select_prior_only(forecasts, metric="WAPE")
    run_id = secrets.token_urlsafe(12)
    RESULT_CACHE[run_id] = {
        "metrics": summary.to_csv(index=False),
        "lead_metrics": by_lead.to_csv(index=False),
        "forecasts": forecasts.to_csv(index=False),
    }

    n_periods = len(series)
    if frequency == "daily":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} day(s)" if mode == "single" else "all leads from 1 to 30 days"
        )
    elif frequency == "weekly":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} week(s)" if mode == "single" else "all leads from 1 to 4 weeks"
        )
    else:
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} month(s)" if mode == "single" else "all leads from 1 to 4 months"
        )

    return render_template(
        "index.html",
        frequency=frequency,
        mode=mode,
        horizon=horizon,
        max_origins=max_origins,
        results=_format_summary(summary),
        lead_results=_format_lead_scores(by_lead),
        latest_rows=_format_latest(latest),
        selection_available=selection["available"],
        selection_reason=selection["reason"],
        selection_warmup_count=selection["warmup_count"],
        selection_rows=_format_selection_rows(selection["selections"]),
        selection_summary=_format_selection_summary(selection["summary"]),
        failures=result["failures"],
        origins=result["origins"],
        source_name=source_name,
        n_periods=n_periods,
        missing_filled=missing_filled,
        horizon_description=horizon_description,
        chart=_chart_data(latest, by_lead),
        run_id=run_id,
        quarter_note=(frequency == "monthly" and horizon >= 3),
    )


@app.get("/download/<run_id>/<kind>")
def download(run_id: str, kind: str):
    if kind not in {"metrics", "lead_metrics", "forecasts"}:
        abort(404)
    run_data = RESULT_CACHE.get(run_id)
    if run_data is None:
        abort(404)
    return send_file(
        io.BytesIO(run_data[kind].encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"{kind}_{run_id[:8]}.csv",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
