# Historical backtest

The gradient-boosted model had the lowest mean pinball loss in validation and again in the 2021–2025 holdout. Its holdout score was **1.28% lower** than the volatility-adjusted baseline. The volatility-adjusted model scored best in both predefined stress windows, March 2020 and calendar 2022.

| Model | 2015–2020 breaches | Mean pinball loss | 2021–2025 breaches | Mean pinball loss |
| --- | ---: | ---: | ---: | ---: |
| Historical | 87 / 1,511 (5.76%) | 0.14479 | 64 / 1,255 (5.10%) | 0.12231 |
| Volatility-adjusted | 75 / 1,511 (4.96%) | 0.13017 | 64 / 1,255 (5.10%) | 0.11370 |
| Gradient boosting | 63 / 1,511 (4.17%) | 0.12554 | 56 / 1,255 (4.46%) | 0.11224 |

Pinball loss is in percentage points. Lower is better. For a 95% VaR estimate, 5% is the benchmark breach rate. Gradient boosting was more conservative on average by that measure. The 1.28% difference is descriptive and has no confidence interval attached.

## Stress replay

| Model | March 2020 breaches | Mean pinball loss | 2022 breaches | Mean pinball loss |
| --- | ---: | ---: | ---: | ---: |
| Historical | 11 / 22 | 1.86129 | 26 / 251 | 0.17791 |
| Volatility-adjusted | 3 / 22 | 0.78615 | 13 / 251 | 0.16055 |
| Gradient boosting | 7 / 22 | 1.15730 | 24 / 251 | 0.16279 |

On March 16, 2020, the portfolio lost **11.535%**. The thresholds from the historical, volatility-adjusted, and gradient-boosted models were **1.834%, 10.456%, and 4.446%** respectively. All three were breached. Consumer durables contributed **1.449 percentage points** of the loss. Every forecast used returns through March 13, the prior trading day.

## Reproducibility

- The October 2026 archive supplied 263,600 accepted industry-day rows from July 1926 through October 2026. The feature history starts in 2000, with 273 sessions used to initialize the rolling calculations. Forecasts cover 2,766 observed trading days and three models.
- Source ZIP SHA-256 is `2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231`. The upstream archive can be revised. Verify the hash before comparing against this report. [Original archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_daily_CSV.zip)
- The [aggregate JSON](historical-backtest.json) records model settings, yearly results, calibration error, largest breach, and longest consecutive breach streak. The locked evaluation is in commit `67bcc35a3bf4`.

## Audit with SQL

Run this query on the DuckDB produced by `python -m tailrisk build`. It verifies the daily loss directly from the portfolio's weighted industry returns.

```sql
SELECT trading_date, COUNT(*) AS industries,
       ROUND(SUM(loss_contribution), 3) AS loss_pct
FROM fct_contributions
WHERE trading_date = DATE '2020-03-16'
GROUP BY trading_date;
```

To audit the timing of a forecast, inspect `target_date`, `latest_input_date`, and `training_cutoff` in `fct_forecasts`. The ML configuration and library versions are recorded in `model_runs.config_json`. The `run_id` joins forecasts, metrics, and configuration.
