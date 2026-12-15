# AI-Powered Financial Risk Analytics Platform

[![Tests and offline demo](https://github.com/Ahmed-Choudhry/ai-powered-financial-risk-analytics-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Choudhry/ai-powered-financial-risk-analytics-platform/actions/workflows/ci.yml)

A reproducible portfolio risk platform for ten U.S. industries. It combines a tested data pipeline, machine-learning forecasts of next-day downside risk, and Gemini-assisted briefs. The dashboard tracks forecast breaches and lets you replay any evaluated day down to its industry contributions and input dates.

[**Open the live demo**](https://ai-powered-financial-risk-analytics-platform.streamlit.app/)

The public demo uses synthetic returns and makes no requests to an AI provider. In **Daily replay**, choose a date under **Gemini examples** to see a saved brief. The free host may go to sleep between visits. If prompted, wake the app to load the dashboard.

## Run the demo

Create a Python 3.12 environment, install the dependencies, and build the dashboard with an included synthetic data generator. The app prints its local URL when ready.

```console
python -m venv .venv
```

Activate the environment using `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then run the following.

```console
python -m pip install -r requirements.txt
python -m tailrisk demo
```

The demo build needs no market-data download or API key. It runs dbt, fits the models, and launches Streamlit. Open **Model comparison** to compare validation with the holdout, then open **Daily replay** to inspect March 16, 2020. In the synthetic demo, that date contains an artificial market shock.

To work with the actual historical data, run the following.

```console
python -m tailrisk build
python -m tailrisk serve
```

Use `--zip PATH` with the build command if you already have the industry returns archive. The build exports a machine-readable report to `data/backtest.json`. The synthetic demo writes to `data/demo`. Use `--no-serve` to build demo artifacts for CI. See the [historical results](docs/results.md) for the source checksum and evaluation.

## Explore the dashboard

| View | What you can inspect |
| --- | --- |
| **Portfolio** | Cumulative return, drawdown, daily volatility, and return distributions for a selected window. |
| **Model comparison** | Observed losses, forecast thresholds, breach markers, and score tables for validation, holdout, and stress periods. |
| **Daily replay** | Actual loss versus the selected forecast, ranked industry contributions, and a risk brief backed by the day's metrics. |
| **Data quality** | The active source snapshot, changes across versions, warehouse checks, and model-run lineage. |

The redesigned Daily replay chart below uses the historical March 16, 2020 snapshot. Consumer durables contributed the most to the **11.535%** portfolio loss.

![Daily replay chart ranking the ten industries by their contribution to portfolio loss on March 16, 2020](docs/march-16-attribution.png)

## Architecture

```mermaid
flowchart LR
    Source[Industry returns ZIP] --> Ingest[Python ingestion]
    Ingest --> Raw[Versioned ZIP and Parquet]
    Ingest --> Warehouse[DuckDB snapshot catalog]
    Warehouse --> Models[dbt portfolio and feature models]
    Models --> Backtest[Walk-forward forecasting]
    Backtest --> UI[Streamlit dashboard]
    Models --> UI
    UI --> Brief[Auditable risk brief]
```

| Layer | Contract |
| --- | --- |
| Ingestion | A SHA-256 identifies each snapshot. Duplicate downloads are a no-op. The catalog records added, removed, revised, and rejected dates. |
| Analytics | dbt builds daily returns, weighted loss contributions, and rolling features in DuckDB. Tests check data grain, forecast chronology, and contribution reconciliation. |
| Forecasting | A historical percentile, volatility-adjusted percentile, and quantile boosting predict the same dates and loss sign convention. Each stored forecast has a source hash, latest feature date and training cutoff. |
| Reporting | The dashboard shows portfolio performance, model calibration, stress periods, day detail, and data lineage. The JSON output records the scoring metrics and run configuration. |

## Method

The simulated portfolio holds 10% in each industry at the start of each trading day. Each **industry** series is value-weighted within that industry. Positive loss means the portfolio fell. A forecast made after day t is evaluated against day t+1's loss. A calibrated 95% Value at Risk estimate should be exceeded about 5% of the time.

- **Historical** uses the 95th percentile of the preceding 252 daily losses.
- **Volatility-adjusted** standardizes those 252 losses by their own preceding 21-session volatility, then rescales their 95th percentile by the current 21-session volatility.
- **Gradient boosting** predicts the loss quantile from the preceding daily loss, industry dispersion, and 5-, 21-, and 63-session volatility. It refits at the start of each year with earlier observations. [scikit-learn quantile regression](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_quantile.html)

Model selection uses 2015–2020 mean pinball loss. The 2021–2025 period assesses the locked approach in an expanding-window replay using only earlier observations at each refit. Report breach rates, longest breach streak, and the largest miss next to pinball loss. The two stress windows are March 2020 and calendar 2022. [Pinball loss definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html)

## Optional AI brief

The [saved Gemini selections](docs/gemini-demo.json) cover March 16, 2020, June 13, 2022, and April 7, 2025 in the synthetic replay. They were generated in Google AI Studio with Gemini 3.1 Flash-Lite and no API key selected. The hosted app loads those selections from the repository and renders the figures locally.

When running locally with Gemini configured, click **Generate AI brief** in **Daily replay**. Gemini 3.1 Flash-Lite selects from structured fact IDs. Python validates that selection and renders the figures. A missing key, exhausted quota, invalid response, or unavailable provider leaves the fact-based Python summary in place. The local feature makes one request per click and has no paid-provider fallback. [Gemini model and pricing](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite#pricing)

Use a key from a dedicated Google AI Studio project marked **Free tier**, with Cloud Billing unlinked. Set `TAILRISK_GEMINI_FREE_TIER_KEY` in your local environment. To export examples from the synthetic database, run `python -m tailrisk demo --no-serve` followed by `python -m tailrisk.gemini_demo`. The export saves only the snapshot hash and Gemini's selected fact IDs. The hosted dashboard can replay that export without a provider key. This keeps the public app API-free, including in regions where Google requires paid access for Gemini API clients. [Gemini API billing](https://aistudio.google.com/docs/billing) · [Gemini API terms](https://aistudio.google.com/docs/terms#use-restrictions)

## Tests and packaging

```console
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m tailrisk demo --no-serve
python scripts/smoke_dashboard.py
```

GitHub Actions runs these checks using synthetic data. The **Historical backtest** workflow can also be triggered manually to fetch the current source and export a fresh aggregate report. An optional container runs the same demo.

```console
docker build -t ai-powered-financial-risk-analytics-platform .
docker run --rm -p 127.0.0.1:8501:8501 ai-powered-financial-risk-analytics-platform
```

## Data and limitations

The historical source is the Kenneth R. French Data Library's daily 10 Industry Portfolios archive. Downloaded returns and local warehouse files are excluded from version control. The synthetic dataset generator is included for repeatable offline demos and tests. [Source and construction notes](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_10_ind_port.html)

The historical replay uses a single archive vintage. Publications lag the trading dates and source revisions may change old observations. The simulated portfolio assumes daily rebalancing without costs. Stress windows have limited samples, and the results describe this retrospective portfolio and evaluation period.
