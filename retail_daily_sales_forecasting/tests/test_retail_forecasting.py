import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import retail_forecasting as rf


class RetailForecastingTests(unittest.TestCase):
    def test_source_aggregates_to_complete_months_without_daily_zero_fill(self):
        cleaned, monthly = rf.load_monthly_sales()
        self.assertEqual(len(cleaned), 999)
        self.assertEqual(len(monthly), 24)
        self.assertEqual(monthly.index[0], pd.Timestamp("2023-01-01"))
        self.assertEqual(monthly.index[-1], pd.Timestamp("2024-12-01"))
        self.assertTrue(monthly.notna().all())

    def test_split_is_chronological_and_16_8(self):
        _, monthly = rf.load_monthly_sales()
        train, test = rf.chronological_split(monthly)
        self.assertEqual((len(train), len(test)), (16, 8))
        self.assertLess(train.index.max(), test.index.min())
        self.assertEqual(test.index[0], pd.Timestamp("2024-05-01"))

    def test_missing_month_is_not_silently_zero_filled(self):
        rows = [
            {
                "date": "2023-01-05",
                "store_id": "S1",
                "store_region": "North",
                "product_category": "Books",
                "product_name": "Book",
                "units_sold": 3,
                "unit_price": 5,
                "total_revenue": 15,
                "discount_pct": 0,
            },
            {
                "date": "2023-03-05",
                "store_id": "S1",
                "store_region": "North",
                "product_category": "Books",
                "product_name": "Book",
                "units_sold": 4,
                "unit_price": 5,
                "total_revenue": 20,
                "discount_pct": 0,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing months"):
                rf.load_monthly_sales(path)

    def test_forecasters_use_training_values_and_dates_only(self):
        _, monthly = rf.load_monthly_sales()
        train, test = rf.chronological_split(monthly)
        first = rf.forecast_all(train, test.index)
        altered_test_actuals = test * 1000 + 1_000_000
        self.assertFalse(np.array_equal(test.to_numpy(), altered_test_actuals.to_numpy()))
        second = rf.forecast_all(train, altered_test_actuals.index)
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue(np.isfinite(first.to_numpy()).all())
        self.assertTrue((first.to_numpy() >= 0).all())

    def test_walk_forward_uses_each_actual_only_after_its_forecast(self):
        _, monthly = rf.load_monthly_sales()
        train, test = rf.chronological_split(monthly)

        forecast = rf.walk_forward_forecast(train, test.iloc[:3], rf.forecast_naive)
        expected = pd.Series(
            [train.iloc[-1], test.iloc[0], test.iloc[1]],
            index=test.index[:3],
            name="Forecast",
        )
        pd.testing.assert_series_equal(forecast, expected)

        altered = test.iloc[:3].copy()
        altered.iloc[1] += 500
        altered_forecast = rf.walk_forward_forecast(train, altered, rf.forecast_naive)
        np.testing.assert_array_equal(
            forecast.iloc[:2].to_numpy(),
            altered_forecast.iloc[:2].to_numpy(),
        )
        self.assertNotEqual(forecast.iloc[2], altered_forecast.iloc[2])

    def test_wape_and_mape_accuracy_are_reported_separately(self):
        actual = pd.Series([100.0, 300.0])
        forecast = pd.Series([80.0, 270.0])

        metrics = rf.calculate_metrics(actual, forecast)

        self.assertAlmostEqual(metrics["WAPE"], 0.125)
        self.assertAlmostEqual(metrics["WAPE_accuracy"], 0.875)
        self.assertAlmostEqual(metrics["MAPE"], 0.15)
        self.assertAlmostEqual(metrics["MAPE_accuracy"], 0.85)

    def test_notebooks_define_their_own_helpers_without_module_imports(self):
        notebook_dir = ROOT / "notebooks"
        notebook_paths = sorted(notebook_dir.glob("*.ipynb"))
        self.assertEqual(len(notebook_paths), 8)

        for path in notebook_paths:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                source = "\n".join(
                    "".join(cell["source"])
                    if isinstance(cell["source"], list)
                    else cell["source"]
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                )
                self.assertNotIn("import retail_forecasting", source)
                self.assertNotIn("rf.", source)
                self.assertIn("def clean_sales_rows", source)
                self.assertIn("def aggregate_monthly_sales", source)
                if path.name != "00_data_exploration.ipynb":
                    self.assertIn("def walk_forward_forecast", source)

        individual_models = {
            "01_naive.ipynb": "forecast_naive",
            "02_seasonal_naive.ipynb": "forecast_seasonal_naive",
            "03_arima.ipynb": "forecast_arima",
            "04_sarima.ipynb": "forecast_sarima",
            "05_prophet.ipynb": "forecast_prophet",
            "06_random_forest.ipynb": "forecast_random_forest",
        }
        for filename, model_function in individual_models.items():
            with self.subTest(notebook=filename):
                notebook = json.loads(
                    (notebook_dir / filename).read_text(encoding="utf-8")
                )
                source = "\n".join(
                    "".join(cell["source"])
                    if isinstance(cell["source"], list)
                    else cell["source"]
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                )
                self.assertIn(f"def {model_function}", source)
                self.assertEqual(source.count("def forecast_"), 1)

        comparison = json.loads(
            (notebook_dir / "07_model_comparison.ipynb").read_text(encoding="utf-8")
        )
        comparison_source = "\n".join(
            "".join(cell["source"])
            if isinstance(cell["source"], list)
            else cell["source"]
            for cell in comparison["cells"]
            if cell["cell_type"] == "code"
        )
        for model in (
            "naive",
            "seasonal_naive",
            "arima",
            "sarima",
            "prophet",
            "random_forest",
        ):
            self.assertIn(f"def forecast_{model}", comparison_source)
        self.assertIn("def walk_forward_forecast_all", comparison_source)
        self.assertIn("MAPE-based accuracy (%)", comparison_source)
        self.assertIn("model_comparison_with_training.png", comparison_source)


if __name__ == "__main__":
    unittest.main()
