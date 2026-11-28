import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecasting import (
    auto_select_prior_only,
    forecast_all,
    next_index,
    prepare_series,
    run_backtest,
)


class HorizonForecastingTests(unittest.TestCase):
    def test_daily_gaps_are_filled_with_zero(self):
        raw = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-03"],
            "units_sold": [3, 5],
        })

        series = prepare_series(raw, "daily")

        self.assertEqual(len(series), 3)
        np.testing.assert_array_equal(series.to_numpy(), [3.0, 0.0, 5.0])

    def test_monthly_gaps_are_filled_with_zero(self):
        raw = pd.DataFrame({
            "date": ["2024-01-05", "2024-03-05"],
            "units_sold": [3, 5],
        })

        series = prepare_series(raw, "monthly")

        self.assertEqual(list(series.index), list(pd.date_range("2024-01-01", periods=3, freq="MS")))
        np.testing.assert_array_equal(series.to_numpy(), [3.0, 0.0, 5.0])

    def test_weekly_aggregation_uses_complete_monday_to_sunday_weeks(self):
        raw = pd.DataFrame({
            "date": ["2024-01-03", "2024-01-07", "2024-01-08", "2024-01-14", "2024-01-21"],
            "units_sold": [10, 5, 2, 3, 50],
        })

        series = prepare_series(raw, "weekly")

        self.assertEqual(list(series.index), list(pd.date_range("2024-01-08", periods=2, freq="W-MON")))
        self.assertEqual(series.iloc[0], 5.0)
        self.assertEqual(series.iloc[1], 50.0)

    def test_weekly_aggregation_rejects_data_with_no_complete_week(self):
        raw = pd.DataFrame({
            "date": ["2024-01-03", "2024-01-05"],
            "units_sold": [10, 5],
        })

        with self.assertRaisesRegex(ValueError, "complete Monday-to-Sunday week"):
            prepare_series(raw, "weekly")

    def test_distinct_source_rows_on_one_date_are_both_counted(self):
        raw = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "units_sold": [3, 3],
            "store_id": ["S1", "S2"],
        })

        series = prepare_series(raw, "daily")

        self.assertEqual(series.iloc[0], 6.0)

    def test_monthly_forecast_index_starts_at_next_month(self):
        train = pd.Series(
            [1.0, 2.0],
            index=pd.date_range("2024-01-01", periods=2, freq="MS"),
        )

        result = next_index(train, 3, "monthly")

        self.assertEqual(list(result), list(pd.date_range("2024-03-01", periods=3, freq="MS")))

    def test_forecasters_return_requested_horizon(self):
        train = pd.Series(
            np.arange(1.0, 15.0),
            index=pd.date_range("2024-01-01", periods=14, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=3,
            frequency="daily",
            model_names=("Naive", "Seasonal Naive"),
        )

        self.assertEqual(predictions.shape, (3, 2))
        self.assertEqual(len(failures), 0)
        self.assertTrue(np.isfinite(predictions.to_numpy()).all())

    def test_weekly_prophet_is_deterministic(self):
        periods = np.arange(60, dtype=float)
        train = pd.Series(
            400.0 + 2.0 * periods + 20.0 * np.sin(2.0 * np.pi * periods / 52.0),
            index=pd.date_range("2023-01-02", periods=60, freq="W-MON"),
        )

        first, first_failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Prophet",),
        )
        second, second_failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Prophet",),
        )

        self.assertEqual(first_failures, [])
        self.assertEqual(second_failures, [])
        np.testing.assert_allclose(first.to_numpy(), second.to_numpy(), rtol=0.0, atol=1e-8)

    def test_croston_sba_handles_intermittent_daily_values(self):
        train = pd.Series(
            [0.0, 0.0, 4.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 5.0],
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=3,
            frequency="daily",
            model_names=("Croston SBA",),
        )

        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.shape, (3, 1))
        self.assertTrue((predictions["Croston SBA"] > 0).all())

    def test_weekly_profile_disaggregates_weekly_total_to_days(self):
        train = pd.Series(
            np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 8),
            index=pd.date_range("2024-01-01", periods=56, freq="D"),
        )

        predictions, failures = forecast_all(
            train,
            steps=7,
            frequency="daily",
            model_names=("Weekly Profile",),
        )

        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.shape, (7, 1))
        self.assertAlmostEqual(predictions["Weekly Profile"].sum(), 28.0)

    def test_weekly_horizon_generates_four_weeks(self):
        train = pd.Series(
            np.arange(1.0, 61.0),
            index=pd.date_range("2023-01-02", periods=60, freq="W-MON"),
        )

        predictions, failures = forecast_all(
            train,
            steps=4,
            frequency="weekly",
            model_names=("Naive", "Seasonal Naive"),
        )

        self.assertEqual(predictions.shape, (4, 2))
        self.assertEqual(len(failures), 0)
        self.assertEqual(predictions.index[-1], train.index[-1] + pd.Timedelta(weeks=4))

    def test_rolling_backtest_forecasts_without_using_same_origin_actuals(self):
        series = pd.Series(
            np.arange(1.0, 101.0),
            index=pd.date_range("2024-01-01", periods=100, freq="D"),
        )

        result = run_backtest(
            series,
            horizon=3,
            frequency="daily",
            max_origins=3,
            model_names=("Naive",),
        )

        self.assertEqual(result["summary"].iloc[0]["Forecast points"], 9)
        latest = result["forecasts"].sort_values("Origin date").tail(3)
        self.assertTrue((latest["Forecast"] == latest["Forecast"].iloc[0]).all())
        self.assertEqual(result["by_lead"]["Lead"].nunique(), 3)

    def test_auto_selection_uses_only_actuals_matured_by_each_origin(self):
        origins = pd.date_range("2024-01-01", periods=4, freq="MS")
        actuals = {
            pd.Timestamp("2024-02-01"): 100.0,
            pd.Timestamp("2024-03-01"): 100.0,
            pd.Timestamp("2024-04-01"): 110.0,
            pd.Timestamp("2024-05-01"): 110.0,
            pd.Timestamp("2024-06-01"): 110.0,
            pd.Timestamp("2024-07-01"): 100.0,
            pd.Timestamp("2024-08-01"): 100.0,
        }
        rows = []
        for origin in origins:
            for lead in range(1, 5):
                target = origin + pd.offsets.MonthBegin(lead)
                actual = actuals[target]
                for model, prediction in (("A", 100.0), ("B", 110.0)):
                    rows.append({
                        "Model": model,
                        "Origin date": origin,
                        "Target date": target,
                        "Lead": lead,
                        "Actual": actual,
                        "Forecast": prediction,
                    })

        selection = auto_select_prior_only(pd.DataFrame(rows))

        self.assertTrue(selection["available"])
        first_choice = selection["selections"].iloc[0]
        self.assertEqual(first_choice["Selected model"], "A")
        self.assertEqual(first_choice["Prior origins used"], 2)

    def test_auto_selection_requires_multiple_origins(self):
        rows = pd.DataFrame({
            "Model": ["A", "A", "A"],
            "Origin date": pd.to_datetime(["2024-01-01"] * 3),
            "Target date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "Actual": [1.0, 1.0, 1.0],
            "Forecast": [1.0, 1.0, 1.0],
        })

        selection = auto_select_prior_only(rows)

        self.assertFalse(selection["available"])

    def test_flask_run_page_renders_auto_selection_results(self):
        import app as app_module

        origins = pd.date_range("2024-01-01", periods=4, freq="MS")
        forecasts = pd.DataFrame([
            {
                "Model": model,
                "Origin date": origin,
                "Target date": origin + pd.offsets.MonthBegin(lead),
                "Lead": lead,
                "Actual": 100.0,
                "Forecast": prediction,
            }
            for origin in origins
            for lead in range(1, 3)
            for model, prediction in (("A", 100.0), ("B", 110.0))
        ])
        series = pd.Series(
            [100.0] * 5,
            index=pd.date_range("2024-01-01", periods=5, freq="MS"),
        )
        backtest = {
            "summary": pd.DataFrame([{
                "Model": "A",
                "Forecast points": 8,
                "Successful origins": 4,
                "MAE": 1.0,
                "RMSE": 1.0,
                "WAPE": 0.1,
                "WAPE-based accuracy": 0.9,
                "MAPE": 0.1,
                "MAPE-based accuracy": 0.9,
            }]),
            "by_lead": pd.DataFrame([{
                "Model": "A",
                "Lead": 1,
                "Forecast points": 4,
                "MAE": 1.0,
                "WAPE": 0.1,
                "WAPE-based accuracy": 0.9,
                "MAPE": 0.1,
            }]),
            "forecasts": forecasts,
            "latest_forecast": pd.DataFrame([{
                "Date": pd.Timestamp("2024-05-01"),
                "Actual": 100.0,
                "A": 100.0,
            }]),
            "failures": [],
            "origins": [str(date.date()) for date in origins],
        }
        raw = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="MS"),
            "units_sold": [100.0] * 5,
        })

        with (
            patch.object(app_module, "_read_input", return_value=(raw, "sample.csv")),
            patch.object(app_module, "prepare_series", return_value=series),
            patch.object(app_module, "run_backtest", return_value=backtest),
            patch.object(app_module, "_chart_data", return_value=""),
        ):
            response = app_module.app.test_client().post(
                "/run",
                data={
                    "frequency": "monthly",
                    "mode": "single",
                    "horizon": "2",
                    "max_origins": "4",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Automatic model selection by WAPE", response.data)
        self.assertIn(b"Leakage-safe selector holdout", response.data)
        self.assertIn(b"Chosen model", response.data)
        self.assertIn(b">A<", response.data)

    def test_flask_app_serves_interactive_form_and_health(self):
        import app

        client = app.app.test_client()
        self.assertEqual(client.get("/health").json, {"status": "ok"})
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Run available models", response.data)
        self.assertIn(b"Weekly (1-4 weeks)", response.data)


if __name__ == "__main__":
    unittest.main()
