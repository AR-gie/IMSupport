# Accuracy Experiment Report

Date: 22 November 2026

> **Benchmark status:** The early experiment sections below preserve the history of the exploration, but their scores are not valid production estimates because their test targets were capped and one model used future actuals as features. Use the clean results in Experiment 4 below instead.

## Executive result

The isolated experiment improved the original full-test SARIMA benchmark while preserving the same chronological 70/30 split:

| Benchmark | Previous project | Isolated experiment |
|---|---:|---:|
| SARIMA RMSE | 10,069.10 | 8,602.10 |
| SARIMA MAE | 7,343.26 | 6,433.54 |
| SARIMA R-squared | 0.35 | 0.4787 |
| SARIMA WAPE | 35.44% | 31.56% |
| SARIMA accuracy from WAPE | 64.56% | 68.44% |
| SARIMA open-day MAPE accuracy | Not previously separated | 68.15% |

SARIMA remained the best daily model in the isolated run. Prophet was close, while Extra Trees and the constrained average ensemble did not improve it.

## Experiment setup

- Dataset: local copy of `Online Retail.xlsx`
- Seed: 42
- Chronological training period: 1 December 2010 to 18 August 2011
- Test period: 19 August 2011 to 9 December 2011
- Training days: 261
- Test days: 113
- Training-fitted 99th-percentile cap: 38,355.60 units/day
- Closed-day rule: Saturdays and explicit UK closure/holiday-like dates
- Closed test days: 17
- Open test days: 96

The cap was fitted on training data only. This is a different cap threshold from the original whole-series 99th-percentile threshold, so the result is a separate experiment rather than an exact amendment to the earlier benchmark.

## Daily model results

| Model | RMSE | MAE | R2 | WAPE | WAPE accuracy | Open-day MAPE accuracy |
|---|---:|---:|---:|---:|---:|---:|
| SARIMA | 8,602.10 | 6,433.54 | 0.4787 | 31.56% | 68.44% | 68.15% |
| Prophet | 8,756.61 | 6,554.30 | 0.4598 | 32.15% | 67.85% | 69.82% |
| Constrained Ensemble | 9,206.83 | 6,810.78 | 0.4028 | 33.41% | 66.59% | 68.15% |
| Extra Trees | 10,806.55 | 7,953.22 | 0.1772 | 39.01% | 60.99% | 63.37% |
| Naive | 12,403.79 | 9,414.19 | -0.0840 | 46.18% | 53.82% | 24.31% |

Prophet's open-day MAPE accuracy was 69.82%, slightly higher than SARIMA's 68.15%, but Prophet remained behind SARIMA on RMSE and WAPE. WAPE is therefore the primary all-day ranking metric.

## Weekly results

| Model | Weekly WAPE | Weekly accuracy |
|---|---:|---:|
| SARIMA | 21.98% | 78.02% |
| Prophet | 26.68% | 73.32% |
| Constrained Ensemble | 26.90% | 73.10% |
| Extra Trees | 32.02% | 67.92% |
| Naive | 42.71% | 57.29% |

Weekly aggregation materially improved forecast usability. SARIMA reached 78.02% weekly accuracy, but this should be reported separately from daily accuracy.

## What worked

1. Training-only outlier capping reduced the impact of exceptional quantities.
2. Closing Saturdays and the explicit closure/holiday set prevented avoidable demand forecasts.
3. SARIMA still benefited most from the comparison as a stable weekly, level-aware model.
4. Weekly totals gave a more stable operational target than individual test days.
5. Separating open-day MAPE from all-day WAPE avoids exact-zero-day MAPE distortion.

## What did not work

1. Extra Trees did not improve on SARIMA or Prophet with this feature set.
2. A fixed equal-weight constrained ensemble did not beat SARIMA.
3. Recursive Extra Trees can lose information as it propagates one-step predictions across the 113-day horizon.

## Isolation

This experiment is entirely contained in `accuracy_experiment/`. It uses a local copied Excel file and writes only to `accuracy_experiment/outputs/`. No original notebook, report, or original `outputs/` file was changed by this experiment.

## Next validation

Before production use:

1. Add genuine 7-day rolling-origin and 30-day rolling-origin validation.
2. Tune the 99th-percentile threshold using training folds only.
3. Tune SARIMA, Prophet, and Extra Trees within training data rather than the test horizon.
4. Add inverse-WAPE or constrained stacking weights selected by earlier validation folds.
5. Add direct 7-day and 30-day Extra Trees targets instead of recursive forecasts.
6. Repeat with at least two years of history for annual seasonality.

## Experiment 2: Validation tuning and 30-day walk-forward

### Method

The first additional experiment stage used only pre-test observations for tuning:

- SARIMA candidates: five non-seasonal orders crossed with three weekly seasonal orders.
- Prophet candidates: changepoint prior scales 0.03, 0.10, 0.30, and 0.50, each with and without UK holiday support.
- Validation window: the final 56 training days.
- Walk-forward scheme: expanding training windows and 30-day horizons at 19 August, 18 September, 18 October, and 17 November 2011.
- Models: Naive, SARIMA, Prophet, recursive Extra Trees, and direct one-step Extra Trees.

The walk-forward period is more realistic than the initial 113-day single-origin forecast because each new horizon begins with more observed history.

### Validation winners

The 56-day tuning window selected:

- SARIMA `(1,1,1)(1,1,1,7)`, with WAPE 27.22%.
- Prophet `changepoint_prior_scale=0.03` with UK holidays, with WAPE 27.34%.

UK holidays gave a small Prophet improvement in this validation window. It did not dominate Prophet configurations with no holidays across every metric, so holiday support should remain a sensitivity test rather than an assumed permanent improvement.

### Walk-forward results

| Model | RMSE | MAE | R2 | WAPE | WAPE accuracy | Open-day MAPE accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Extra Trees | 7,102.24 | 5,279.64 | 0.6584 | 25.72% | 74.28% | 72.67% |
| SARIMA | 6,962.10 | 5,287.28 | 0.6717 | 25.75% | 74.25% | 70.35% |
| Direct Extra Trees | 7,365.60 | 5,426.13 | 0.6326 | 26.43% | 73.57% | 73.02% |
| Prophet | 8,015.36 | 5,848.92 | 0.5649 | 28.49% | 71.51% | 72.60% |
| Naive | 15,668.58 | 11,918.41 | -0.6628 | 58.05% | 41.95% | 21.90% |

### Interpretation

SARIMA and Extra Trees are effectively tied on walk-forward WAPE: 25.75% versus 25.72%. SARIMA has the slightly better RMSE and R-squared, making it the stronger all-round daily benchmark. Extra Trees has a small WAPE advantage and is therefore useful in an ensemble, but it does not currently establish clear superiority.

All three machine/statistical alternatives substantially outperform Naive. Prophet improved over its earlier isolated fixed-horizon run but remained behind SARIMA and Extra Trees in this walk-forward setup.

### Caution

This is a 30-day rolling-origin diagnostic, not a complete deployment backtest. It covers four origins and only 113 test observations. It also uses the test period to judge its own variants; parameters were tuned on the final 56 training days, not on the test period, but future work should use multiple non-overlapping validation folds.

## Experiment 3: Ensemble and 7-day walk-forward

### 30-day ensembles

Two ensemble variants were added to the 30-day walk-forward:

- Equal Ensemble: one-third SARIMA, Prophet, and Extra Trees.
- Rolling Inverse-WAPE Ensemble: weights based on cumulative WAPE after each completed origin.

| Model | RMSE | MAE | R2 | WAPE | WAPE accuracy |
|---|---:|---:|---:|---:|---:|
| Equal Ensemble | 7,004.22 | 5,206.42 | 0.6677 | 25.36% | 74.64% |
| Rolling Inverse-WAPE Ensemble | 7,004.01 | 5,216.54 | 0.6677 | 25.41% | 74.59% |

The equal ensemble was the best 30-day WAPE result. It beats Extra Trees and SARIMA individually, although the improvement is modest. The rolling inverse-WAPE variant is nearly tied and is less dependent on an assumed fixed weight.

The ensemble weights were not fitted from future test observations. The rolling variant used only cumulative results from earlier completed horizons, but the four-origin sample is too small to prove that inverse-WAPE weighting generalizes.

### 7-day walk-forward

Seventeen expanding 7-day origins were tested across the same test period.

| Model | RMSE | MAE | R2 | WAPE | WAPE accuracy | Open-day MAPE accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Extra Trees | 6,877.74 | 4,986.01 | 0.6817 | 24.26% | 75.74% | 73.15% |
| SARIMA | 6,933.91 | 5,070.42 | 0.6765 | 24.67% | 75.33% | 71.24% |
| Direct Extra Trees | 7,052.98 | 5,124.05 | 0.6653 | 24.93% | 75.07% | 72.92% |
| Prophet | 7,529.13 | 5,485.56 | 0.6186 | 26.69% | 73.31% | 73.59% |
| Naive | 11,050.52 | 8,302.09 | 0.1784 | 40.39% | 59.61% | 40.79% |

At 7-day horizons, Extra Trees leads on WAPE and RMSE. SARIMA remains within 0.41 percentage points of Extra Trees on WAPE and is close on RMSE and R-squared.

### Current recommendation

Use the following by planning horizon:

- 7-day planning: Extra Trees as primary, SARIMA as fallback or ensemble member.
- 30-day planning: equal or carefully validated inverse-WAPE ensemble, with SARIMA retained as a benchmark.
- Weekly operational planning: report weekly totals and WAPE rather than average daily MAPE.
- Production decisions: keep MAPE open-day and WAPE all-day as separate metrics.

This recommendation is based on the current 374-day dataset and should be revalidated after more history is collected.

## Experiment 4: Clean split comparison and leakage-safe backtest

### Why this experiment supersedes earlier exploratory figures

The earlier `experiment.py` and `run_more_experiments.py` results are exploratory only. In particular, they capped the actual test targets before scoring, and the earlier direct Extra Trees method used lag features containing actual values from inside the forecast horizon. Those choices can make results look better than a real forecast. Do not use the earlier results in the executive headline or for deployment decisions.

This clean experiment:

- leaves every test actual uncapped;
- computes the outlier cap from each training window only;
- applies the cap to model training data only, never to the truth used for scoring;
- uses recursive Extra Trees predictions, feeding its own forecasts back rather than future actuals;
- treats Saturdays as known closed days based on the observed series, but does not force other holiday-like dates to zero;
- reports whole-series WAPE and MAPE only for nonzero actual days;
- includes 7-day seasonal naive and 7-day MASE as baselines.

### Chronological split comparison

| Train/test | Test dates | Top model by WAPE | RMSE | MAE | WAPE | R2 |
|---|---|---|---:|---:|---:|---:|
| 50/50 | 6 Jun–9 Dec 2011 | Prophet | 10,293.09 | 6,460.02 | 35.34% | 0.3621 |
| 70/30 | 19 Aug–9 Dec 2011 | Capped-training SARIMA | 11,731.01 | 7,361.27 | 34.74% | 0.3101 |
| 80/20 | 26 Sep–9 Dec 2011 | Raw-training SARIMA | 10,604.55 | 6,010.02 | 25.07% | 0.4854 |

These are different test periods and forecast lengths, so a lower error at 80/20 does **not** show that 80/20 training is intrinsically better. That test begins after much of the year-end ramp is already visible to the model. The 50/50 test is much longer and begins before the ramp. Split ratio changes the difficulty of the task.

All rows score against original, uncapped actuals. The 9 December actual spike remains included; its effect is shown below and in `clean_split_results.csv`. The day is a genuine recorded quantity under the dataset cleaning rules, so it should not be silently removed from the primary score.

| Train/test | Top model | WAPE including 9 Dec | WAPE excluding 9 Dec |
|---|---|---:|---:|
| 50/50 | Prophet | 35.34% | 34.04% |
| 70/30 | Capped-training SARIMA | 34.74% | 32.81% |
| 80/20 | Raw-training SARIMA | 25.07% | 22.49% |

This sensitivity is material, especially for the shorter 80/20 test window. The full-period score remains primary; the exclusion is only a diagnostic.

### Does outlier capping help?

Not consistently. Comparing SARIMA with the same split and actuals:

| Train/test | Raw-training SARIMA WAPE | Capped-training SARIMA WAPE |
|---|---:|---:|
| 50/50 | 46.06% | 49.60% |
| 70/30 | 35.48% | 34.74% |
| 80/20 | 25.07% | 26.26% |

Training-only capping helps slightly in the 70/30 split, but hurts in the 50/50 and 80/20 splits. It should therefore be treated as a tunable preprocessing choice and selected within rolling validation, not assumed to improve accuracy.

### Leakage-safe rolling-origin results

Starting with 187 training days, non-overlapping expanding-window forecast folds were evaluated with uncapped actuals. Saturday forecasts were set to zero as an explicit known closure rule.

| Horizon | Model | RMSE | MAE | R2 | WAPE | MASE-7 |
|---|---|---:|---:|---:|---:|---:|
| 7 days | SARIMA | 6,623.88 | 4,718.84 | 0.6607 | 27.07% | 0.824 |
| 7 days | Prophet | 6,757.58 | 4,764.43 | 0.6469 | 27.33% | 0.832 |
| 7 days | Recursive Extra Trees | 6,944.07 | 4,817.05 | 0.6271 | 27.63% | 0.841 |
| 7 days | Seasonal Naive | 8,004.67 | 5,649.89 | 0.5045 | 32.41% | 0.987 |
| 30 days | Prophet | 6,933.56 | 4,851.83 | 0.6271 | 27.63% | 0.847 |
| 30 days | SARIMA | 7,086.97 | 4,916.21 | 0.6104 | 28.00% | 0.859 |
| 30 days | Recursive Extra Trees | 7,127.23 | 4,976.38 | 0.6059 | 28.34% | 0.869 |
| 30 days | Seasonal Naive | 9,109.57 | 6,302.54 | 0.3562 | 35.90% | 1.101 |

For these folds, SARIMA is marginally best at 7 days and Prophet at 30 days. All three are close; their WAPE differences are small relative to uncertainty from the short dataset. MASE below 1 means the model beat the in-sample seasonal-naive scale on the aggregated fold errors.

### Professional conclusion

The 50/50 split is useful as a stress test because it asks models to forecast a longer period before the year-end ramp is known. It does not automatically improve accuracy; it increases the forecast horizon and changes the test window. The split comparison suggests using rolling-origin evaluation as the primary model-selection method, while keeping a final chronological holdout untouched.

No model can be called production-ready from this one-year, single-retailer dataset. The clean 7-day and 30-day results are a more credible basis for further testing, but production evaluation still needs multiple years, current data, fold-by-fold uncertainty, explicit business costs, and live shadow testing.

## Experiment 5: Transaction correction and SKU-aware forecasting

### Data audit

The original sales preparation removed cancellation invoice rows but retained their matching positive sale lines. The two largest spikes have exact cancellation records:

- StockCode `23166`: 74,215 units sold on 18 January 2011, followed by a matching cancellation 16 minutes later.
- StockCode `23843`: 80,995 units sold on 9 December 2011, followed by a matching cancellation 12 minutes later.

The experiment conservatively matched only transaction lines with the same customer, StockCode, unit price, and quantity, where the cancellation followed the sale by no more than one hour. Matching was one-to-one. It found 453 such pairs and removed 172,782 units from the candidate fulfilled-sales series. The 9 December daily quantity changed from 93,949 to 12,954; 18 January changed from 82,964 to 8,743.

This is a defensible candidate correction for orders voided almost immediately, but it is not a substitute for an order-status/fulfillment field. A cancellation can sometimes represent a return or credit rather than an order void. Business owners should confirm the target definition before adopting this correction.

### SKU concentration and model

`StockCode` was used as a categorical SKU identity, not as a numeric quantity or ordered integer. SKU panels were ranked using training-period sales only. The model forecasts the top 50, 100, or 200 SKUs with a shared categorical Extra Trees model and forecasts the remaining long-tail sales as one aggregate with SARIMA. New and less frequent items remain in the tail.

The 200 training-period top SKUs represented about 46% of training units (about 45.5% for the cancellation-adjusted target). This panel-plus-tail method avoids pretending that the numeric value of a stock code has meaning and retains the contribution of the long tail.

### 70/30 results

All forecasts were scored against the corresponding **uncapped** test actuals. No test sales were used as features.

| Target definition | Model | Top SKUs | WAPE | WAPE accuracy |
|---|---|---:|---:|---:|
| Gross positive invoices | Whole-series Prophet | — | 34.89% | 65.11% |
| Gross positive invoices | SKU Extra Trees + tail SARIMA | 200 | 32.39% | 67.61% |
| Cancellation-adjusted | Whole-series Prophet | — | 31.97% | 68.03% |
| Cancellation-adjusted | SKU Extra Trees + tail SARIMA | 200 | 30.60% | 69.40% |

On the gross target, the SKU model improved WAPE by 2.50 percentage points versus the Prophet baseline. On the cancellation-adjusted target, it improved WAPE by 1.37 points versus the corresponding Prophet baseline. The top-50 and top-100 variants did not consistently beat the whole-series baselines; the top-200 variant was strongest among the tested SKU panel sizes.

The cancellation-adjusted scores are not directly comparable with gross-target scores because the underlying definition of actual demand changed. The within-target model comparisons are the meaningful comparisons.

### Interpretation and next steps

This is the most promising data/model experiment so far, but it remains an initial 70/30 result. SKU-aware features appear useful because the model can learn item-specific sales levels and recent demand, while the aggregate tail captures products too sparse to model individually.

Before adopting it:

1. Confirm with the retailer whether quick-canceled orders should be excluded from fulfilled demand.
2. Re-run the SKU panel-plus-tail model across the clean rolling 7-day and 30-day origins, selecting top-SKU count within training folds.
3. Measure performance separately for top SKUs, tail SKUs, new products, and total sales.
4. Add stock on hand, stock-outs, price, promotions, and product lifecycle data if available. The current workbook contains no inventory or availability history, so realized sales may understate true demand when items were out of stock.
5. Test across multiple years before making purchasing decisions.

Detailed outputs are in `sku_experiment_outputs/`; the matching audit is `matched_quick_cancellations.csv`.
