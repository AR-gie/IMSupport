# Findings: retail-daily-sales monthly forecast

## Dataset facts

- Input: `retail-daily-sales.csv` (1,000 rows, 9 columns).
- Date range: 5 January 2023 to 31 December 2024.
- Distinct recorded dates: 546 out of 727 calendar days.
- One row has missing `units_sold` and other numeric sales fields; it is excluded from the target.
- The data contains 20 stores, 5 regions, 8 product categories, and 40 product names with non-missing names.
- Monthly aggregation yields all 24 calendar months from January 2023 through December 2024.
- The screenshot visual is monthly `units_sold`, so monthly total units is the primary target.

## Data handling decisions

1. Parse dates and numeric sales fields; discard exact duplicate rows and records missing a usable date or `units_sold`.
2. Exclude negative `units_sold` values; do not cap high values without evidence that they are data errors.
3. Aggregate observed `units_sold` by calendar month.
4. Verify that every month in the covered period exists. The script errors rather than silently filling a missing month with zero.
5. Do not treat absent daily records as zero sales. The CSV is sparse by date, and missing daily activity is not established by the data.
6. Do not use `store_id`, category, or product as a numeric feature in this univariate total-series comparison. Those columns are candidates for a future hierarchical forecast.

## Rolling benchmark protocol

Chronological 70/30 split:

- Initial history: January 2023–April 2024 (16 monthly observations).
- Evaluation: May–December 2024 (8 one-month-ahead forecasts).
- For each test month, the model sees only months before it. Its actual is added to history only after that forecast, so later forecasts can respond to newly observed sales.
- Fixed model specifications; no tuning on the test window.
- Models: Naive, Seasonal Naive, ARIMA(1,1,1), SARIMA(1,1,1)(1,1,1,12), Prophet, and Random Forest.

## Results

All scores use the same eight sequential one-month-ahead forecasts. WAPE-based accuracy is `1 - WAPE`; MAPE-based accuracy is `1 - MAPE`. Both are relative-error complements, not percentages of exact predictions. RMSE and MAE are in units; R-squared is unitless; WAPE and MAPE are percentages.

| Model | WAPE-based accuracy | MAPE-based accuracy | WAPE | MAPE | MAE (units) | RMSE (units) | R² | Forecast range (units) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prophet | **92.03%** | **91.36%** | **7.97%** | **8.64%** | **335.95** | 504.47 | -0.2666 | 236.5 |
| ARIMA | 90.99% | 90.58% | 9.01% | 9.42% | 379.40 | **468.28** | -0.0913 | 135.1 |
| Random Forest | 89.70% | 89.06% | 10.30% | 10.94% | 433.90 | 531.29 | -0.4048 | 541.3 |
| Naive | 87.50% | 87.26% | 12.50% | 12.74% | 526.75 | 745.20 | -1.7638 | 1,645.0 |
| Seasonal Naive | 82.02% | 81.51% | 17.98% | 18.49% | 757.38 | 896.65 | -3.0014 | 2,912.0 |
| SARIMA | 65.51% | 65.89% | 34.49% | 34.11% | 1,452.83 | 1,832.06 | -15.7047 | 5,292.8 |

The forecast range is the highest minus lowest prediction during the test, not a measure of accuracy. The actuals ranged 1,645 units. Prophet and ARIMA are the most stable; Naive follows the prior month's value and moves most naturally but has larger errors. Random Forest has a wider forecast range than Prophet and ARIMA while retaining an 89.70% WAPE-based score.

## How to interpret the metrics and their trade-offs

No single metric describes forecast quality completely. Choose the primary metric based on the cost of a miss, and use the others as diagnostics.

### R-squared: informative, but not the primary selection metric here

R² is `1 - (sum of squared forecast errors / sum of squared deviations of actuals from their test-period mean)`. A negative value means the model's squared errors exceeded those of a constant forecast equal to the **mean of the eight test actuals**. Prophet's R² of -0.2666 means its squared error was about 26.7% larger than that retrospective mean reference.

That result is worth reporting: every model performed worse than that retrospective mean on squared error. However, the test-period mean is not available when forecasts are made, so it is not a deployable forecast baseline. R² also depends strongly on how much the actuals vary around their mean; it does not express error in units or as a share of sales. Here, monthly totals are all in the thousands while the holdout contains only eight observations. A model can therefore have a single-digit WAPE and still have negative R² if its squared errors are larger than the holdout's variation around its mean.

R² is not irrelevant. It is a useful diagnostic of fit relative to the test mean, and a negative result warns against claiming that these models explain the holdout's variation well. It is not, on its own, a reason to discard a forecast that has acceptable business-scale errors, nor should it be treated as an “accuracy percentage.” For model selection, compare against a forecast baseline available at prediction time (such as Naive), and prioritize an error measure tied to the operational cost.

### RMSE: sensitive to large misses

Root Mean Squared Error squares each error before averaging and then returns the result in units sold. It penalizes a few large misses more heavily than MAE. ARIMA is best by RMSE (468.28 units), followed by Prophet (504.47); the highly variable SARIMA forecasts create a much larger RMSE.

Use RMSE when unusually large forecast misses are disproportionately costly, such as a substantial stock shortage. Its trade-off is that one unusual month can dominate the score, especially with just eight test months. It is an absolute-scale measure, so it does not normalize for sales volume.

### MAE: understandable average miss in units

Mean Absolute Error averages the absolute monthly difference between forecast and actual. Prophet's MAE is 335.95 units: in this rolling test, its average absolute monthly miss was about 336 units.

MAE is straightforward to communicate and does not square large errors, so it is less dominated by a single spike than RMSE. It still gives each month the same unit-scale penalty and does not show relative error. A 300-unit miss can be minor for a high-volume month and important for a low-volume month.

### WAPE: volume-weighted relative error

Weighted Absolute Percentage Error is `sum(abs(actual - forecast)) / sum(abs(actual))`. Prophet has the lowest WAPE at 7.97%, followed by ARIMA at 9.01% and Random Forest at 10.30%. It weights larger-volume months more because their units contribute more to the denominator.

WAPE is useful when the business cares about total units forecast across the period and when monthly volumes differ. It can hide poor performance in a smaller month, and it is undefined when total actual volume is zero. It is not the percentage of individual forecasts that were “correct.”

### MAPE: equal weight per non-zero month

Mean Absolute Percentage Error averages each month's absolute error divided by that month's actual. Prophet is lowest at 8.64%; ARIMA is 9.42% and Random Forest is 10.94%. In this test set, every monthly actual is non-zero, so all eight months contribute.

MAPE makes errors comparable across months and gives each month equal weight regardless of volume. It can become extremely large when actuals are near zero and is undefined for zero actuals; implementations that omit zero months can also make comparisons misleading if zero-volume periods matter. WAPE is often safer for aggregating total sales volume.

### “Accuracy” derived as `1 - error`

The output JSON and comparison chart include `WAPE_accuracy` (`1 - WAPE`) and `MAPE_accuracy` (`1 - MAPE`). WAPE-based accuracy is volume-weighted; MAPE-based accuracy weights each non-zero month equally. Prophet scores 92.03% and 91.36%, respectively; Random Forest scores 89.70% and 89.06%. Neither is the share of forecasts that matched actuals, a hit rate, or a probability of being right. MAPE-based accuracy can be negative if MAPE exceeds 100%. Label each score with its metric and formula.

## Monthly model-routing concept and caveats

- **No single model is designated as the overall winner.** The intended operating design runs all six models and sends one selected model forecast for each month. The model may change month to month; for example, January could use Prophet and February could use Naive. Those assignments are illustrative only, not results measured or chosen by this benchmark.
- The current comparison notebook generates all six candidate forecasts and compares them; it does not yet implement the monthly selector. A selector must choose using only information available before the forecast month, such as previously observed rolling validation errors. It must not choose using the target month's actual.
- The eight-month aggregate scores and graph help assess model trade-offs, but they do not establish which model should serve each calendar month. There is only one test observation for each of May through December, and annual-model support is short.
- Naive moves most because it repeats the latest actual (1,645-unit forecast range), but its WAPE-based accuracy is lower at 87.50%. The prior month does not reliably predict a sudden jump or drop.
- No model or monthly routing policy is production-ready based on this small exploratory benchmark. Validate the selector with longer rolling-origin backtests before using its monthly choices operationally.
- Seasonal Naive and SARIMA use a 12-month annual period, but training has only 16 months—barely more than one annual cycle. Their seasonal estimates are weakly supported. SARIMA emitted statsmodels warnings about too few observations for seasonal parameter initialization.
- Prophet annual seasonality is disabled because 16 training months are not enough to estimate a reliable annual curve.
- Sparse daily dates mean daily totals cannot be interpreted as a complete daily demand series without confirming that absent records indicate zero activity. Monthly aggregation avoids manufacturing 181 daily zeros.
- The CSV does not include stock availability, stock-outs, promotions at known future dates, or order-fulfillment status. Units sold can differ from latent customer demand.
- No hyperparameters or monthly model assignments were tuned on the test. The next professional step is to collect multiple years and use rolling-origin validation to evaluate a month-by-month selector, then choose a cost-based metric aligned with replenishment decisions. The current backtest represents refreshing one-month-ahead candidate forecasts after each month closes; it is not an eight-month forecast issued all at once.

## Reproducibility

The detailed forecasts and metrics are in `outputs/`. Run `notebooks/07_model_comparison.ipynb` to recreate the benchmark. `model_comparison.png` shows the rolling test period; `model_comparison_with_training.png` adds the full training history. Each individual model notebook also saves a separate full-history chart. Setup instructions are in `HOW_TO_RUN.md`.
