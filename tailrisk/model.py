"""Train past-only risk models and audit their one-day loss forecasts."""

from __future__ import annotations

from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

QUANTILE = 0.95
FIRST_VALIDATION_YEAR = 2015
LAST_VALIDATION_YEAR = 2020
FINAL_YEAR = 2025
FEATURE_COLUMNS = ("last_loss", "dispersion", "vol_5", "vol_21", "vol_63")
MODEL_SETTINGS = {
    "loss": "quantile",
    "alpha": QUANTILE,
    "n_estimators": 80,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_samples_leaf": 40,
    "random_state": 42,
}
MODEL_COLUMNS = {
    "historical": "hist",
    "volatility_adjusted": "scaled",
}
STRESS_WINDOWS = {
    "stress_2020_03": (date(2020, 3, 1), date(2020, 3, 31)),
    "stress_2022": (date(2022, 1, 1), date(2022, 12, 31)),
}

TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_runs (
    run_id VARCHAR PRIMARY KEY,
    source_sha256 VARCHAR NOT NULL,
    source_revision VARCHAR,
    evaluated_at_utc TIMESTAMPTZ NOT NULL,
    config_json JSON NOT NULL,
    validation_winner VARCHAR NOT NULL,
    end_year INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fct_forecasts (
    run_id VARCHAR NOT NULL,
    source_sha256 VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    split VARCHAR NOT NULL,
    target_date DATE NOT NULL,
    latest_input_date DATE NOT NULL,
    training_cutoff DATE NOT NULL,
    forecast_loss DOUBLE NOT NULL,
    actual_loss DOUBLE NOT NULL,
    breach BOOLEAN NOT NULL,
    pinball_loss DOUBLE NOT NULL,
    PRIMARY KEY (run_id, model, target_date),
    CHECK (latest_input_date < target_date),
    CHECK (training_cutoff <= latest_input_date),
    CHECK (pinball_loss >= 0)
);
CREATE TABLE IF NOT EXISTS mart_backtest (
    run_id VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    period VARCHAR NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    n_predictions INTEGER NOT NULL,
    n_breaches INTEGER NOT NULL,
    breach_rate DOUBLE NOT NULL,
    calibration_gap DOUBLE NOT NULL,
    mean_pinball_loss DOUBLE NOT NULL,
    max_breach_gap DOUBLE NOT NULL,
    longest_breach_streak INTEGER NOT NULL,
    PRIMARY KEY (run_id, model, period)
);
"""


def _load_features(con: duckdb.DuckDBPyConnection, end_year: int) -> pd.DataFrame:
    """Read the active snapshot and fail clearly on incomplete feature history."""
    try:
        data = con.execute(
            """
            SELECT source_sha256, target_date, latest_input_date, actual_loss,
                   last_loss, dispersion, vol_5, vol_21, vol_63, hist, scaled
            FROM mart_features
            WHERE target_date BETWEEN ? AND ?
            ORDER BY target_date
            """,
            [date(2000, 1, 1), date(end_year, 12, 31)],
        ).df()
    except duckdb.CatalogException as exc:
        raise ValueError("Build the warehouse before running the backtest.") from exc

    if data.empty or data["source_sha256"].isna().any():
        raise ValueError("No complete feature snapshot is available.")
    if data["source_sha256"].nunique() != 1:
        raise ValueError("The feature mart must expose one active snapshot.")
    for column in ("target_date", "latest_input_date"):
        data[column] = pd.to_datetime(data[column])
    if data["target_date"].duplicated().any():
        raise ValueError("The feature mart has duplicate forecast target dates.")
    if data["latest_input_date"].isna().any() or not (
        data["latest_input_date"] < data["target_date"]
    ).all():
        raise ValueError("Each forecast input date must precede its target date.")
    numeric = ["actual_loss", *FEATURE_COLUMNS, *MODEL_COLUMNS.values()]
    if not np.isfinite(data.loc[:, numeric].to_numpy(dtype=float)).all():
        raise ValueError("The feature mart contains missing or non-finite values.")

    expected_years = set(range(FIRST_VALIDATION_YEAR, end_year + 1))
    actual_years = set(data["target_date"].dt.year)
    missing_years = sorted(expected_years - actual_years)
    if missing_years:
        years = ", ".join(map(str, missing_years))
        raise ValueError(f"No forecast targets in required evaluation years {years}.")
    evaluated = data.loc[data["target_date"].dt.year.isin(expected_years), "target_date"]
    year_ends = evaluated.groupby(evaluated.dt.year).agg(["min", "max"])
    partial = year_ends.loc[
        (year_ends["min"].dt.month != 1) | (year_ends["min"].dt.day > 10)
        | (year_ends["max"].dt.month != 12) | (year_ends["max"].dt.day < 24)
    ]
    if not partial.empty:
        years = ", ".join(map(str, partial.index))
        raise ValueError(f"Forecast dates do not span required calendar years {years}.")
    training_count = int((data["target_date"].dt.year < FIRST_VALIDATION_YEAR).sum())
    if training_count < MODEL_SETTINGS["min_samples_leaf"] * 2:
        raise ValueError("At least 80 feature rows before 2015 are required for training.")
    return data


def _predict(data: pd.DataFrame, end_year: int) -> pd.DataFrame:
    """Refit each January and hold the fitted estimator fixed until next year."""
    all_predictions = []
    target_year = data["target_date"].dt.year
    for year in range(FIRST_VALIDATION_YEAR, end_year + 1):
        train = data.loc[target_year < year]
        current = data.loc[target_year == year]
        regressor = GradientBoostingRegressor(**MODEL_SETTINGS)
        regressor.fit(train.loc[:, list(FEATURE_COLUMNS)], train["actual_loss"])

        daily = current.loc[:, ["target_date", "latest_input_date", "actual_loss"]].copy()
        daily["split"] = "validation" if year <= LAST_VALIDATION_YEAR else "holdout"
        for model, column in MODEL_COLUMNS.items():
            baseline = daily.assign(
                model=model,
                forecast_loss=current[column],
                training_cutoff=current["latest_input_date"],
            )
            all_predictions.append(baseline)
        fitted = daily.assign(
            model="gradient_boosting",
            forecast_loss=regressor.predict(current.loc[:, list(FEATURE_COLUMNS)]),
            training_cutoff=train["target_date"].max(),
        )
        all_predictions.append(fitted)

    predictions = pd.concat(all_predictions, ignore_index=True)
    error = predictions["actual_loss"] - predictions["forecast_loss"]
    predictions["breach"] = error > 0
    predictions["pinball_loss"] = np.maximum(QUANTILE * error, (QUANTILE - 1) * error)
    return predictions.sort_values(["target_date", "model"], ignore_index=True)


def _longest_streak(flags: pd.Series) -> int:
    streak = longest = 0
    for breach in flags:
        streak = streak + 1 if breach else 0
        longest = max(streak, longest)
    return longest


def _summarize(predictions: pd.DataFrame, end_year: int) -> pd.DataFrame:
    target = predictions["target_date"]
    windows = {
        "validation": (date(2015, 1, 1), date(2020, 12, 31)),
        **{str(year): (date(year, 1, 1), date(year, 12, 31))
           for year in range(FIRST_VALIDATION_YEAR, end_year + 1)},
        **STRESS_WINDOWS,
    }
    if end_year > LAST_VALIDATION_YEAR:
        windows["holdout"] = (date(2021, 1, 1), date(end_year, 12, 31))
    records = []
    for period, (start, end) in windows.items():
        if start.year > end_year:
            continue
        in_window = target.between(pd.Timestamp(start), pd.Timestamp(end))
        subset = predictions.loc[in_window].sort_values("target_date")
        if subset.empty:
            raise ValueError(f"No trading days available in required period {period}.")
        for model, rows in subset.groupby("model"):
            breach_rate = float(rows["breach"].mean())
            max_breach = float((rows["actual_loss"] - rows["forecast_loss"]).max())
            records.append({
                "model": model,
                "period": period,
                "start_date": start,
                "end_date": end,
                "n_predictions": len(rows),
                "n_breaches": int(rows["breach"].sum()),
                "breach_rate": breach_rate,
                "calibration_gap": abs(breach_rate - (1 - QUANTILE)),
                "mean_pinball_loss": float(rows["pinball_loss"].mean()),
                "max_breach_gap": max(0.0, max_breach),
                "longest_breach_streak": _longest_streak(rows["breach"]),
            })
    return pd.DataFrame.from_records(records)


def _run_config(
    data: pd.DataFrame, end_year: int, source_revision: str | None
) -> dict:
    input_csv = data.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g")
    return {
        "method_version": 1,
        "feature_digest": sha256(input_csv.encode("utf-8")).hexdigest(),
        "source_revision": source_revision,
        "quantile": QUANTILE,
        "loss_unit": "percentage points",
        "refit": "expanding window, each calendar year",
        "features": list(FEATURE_COLUMNS),
        "baseline_window_sessions": 252,
        "volatility_scale_window_sessions": 21,
        "gradient_boosting": MODEL_SETTINGS,
        "validation_selection": "lowest mean pinball loss, alphabetical model ID breaks ties",
        "first_validation_year": FIRST_VALIDATION_YEAR,
        "last_validation_year": LAST_VALIDATION_YEAR,
        "end_year": end_year,
        "stress_windows": {
            name: [start.isoformat(), end.isoformat()]
            for name, (start, end) in STRESS_WINDOWS.items()
        },
        "libraries": {
            "duckdb": duckdb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def _write_report(path: Path, report: dict) -> None:
    """Replace the JSON report only after the complete document is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_backtest(
    db_path: Path,
    end_year: int = FINAL_YEAR,
    *,
    report_path: Path | None = None,
    source_revision: str | None = None,
) -> dict:
    """Persist forecasts and metrics for validation or the full fixed holdout."""
    if end_year not in (LAST_VALIDATION_YEAR, FINAL_YEAR):
        raise ValueError("Choose end year 2020 for validation or 2025 for the full holdout.")
    if not db_path.is_file():
        raise ValueError("Build the warehouse before running the backtest.")
    with duckdb.connect(str(db_path)) as con:
        con.execute("SET TimeZone = 'UTC'")
        data = _load_features(con, end_year)
        config = _run_config(data, end_year, source_revision)
        config_json = json.dumps(config, sort_keys=True)
        run_id = sha256(config_json.encode("utf-8")).hexdigest()
        if report_path is not None and report_path.resolve() == db_path.resolve():
            raise ValueError("Choose a report path separate from the database.")

        con.execute("BEGIN TRANSACTION")
        try:
            con.execute(TABLE_SCHEMA)
            exists = con.execute(
                "SELECT 1 FROM model_runs WHERE run_id = ?", [run_id]
            ).fetchone()
            if exists is None:
                source = str(data["source_sha256"].iloc[0])
                forecasts = _predict(data, end_year).assign(
                    run_id=run_id, source_sha256=source,
                )
                metrics = _summarize(forecasts, end_year).assign(run_id=run_id)
                validation = metrics.loc[metrics["period"] == "validation"]
                winner = validation.sort_values(
                    ["mean_pinball_loss", "model"]
                )["model"].iloc[0]
                con.execute(
                    """
                    INSERT INTO model_runs
                        (run_id, source_sha256, source_revision, evaluated_at_utc,
                         config_json, validation_winner, end_year)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [run_id, source, source_revision, datetime.now(timezone.utc),
                     config_json, winner, end_year],
                )
                con.register("forecast_rows", forecasts)
                con.register("metric_rows", metrics)
                con.execute("INSERT INTO fct_forecasts BY NAME SELECT * FROM forecast_rows")
                con.execute("INSERT INTO mart_backtest BY NAME SELECT * FROM metric_rows")
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        run_cursor = con.execute(
            "SELECT * EXCLUDE (config_json) FROM model_runs WHERE run_id = ?", [run_id]
        )
        run = dict(zip([col[0] for col in run_cursor.description], run_cursor.fetchone()))
        run["evaluated_at_utc"] = run["evaluated_at_utc"].astimezone(timezone.utc).isoformat()
        metrics_cursor = con.execute(
            """
            SELECT * EXCLUDE (run_id)
            FROM mart_backtest
            WHERE run_id = ?
            ORDER BY period, model
            """,
            [run_id],
        )
        columns = [col[0] for col in metrics_cursor.description]
        metrics = [dict(zip(columns, row)) for row in metrics_cursor.fetchall()]
        for metric in metrics:
            for key in ("start_date", "end_date"):
                metric[key] = metric[key].isoformat()
        report = {**run, "config": config, "metrics": metrics}

    if report_path is not None:
        _write_report(report_path, report)
    return report
