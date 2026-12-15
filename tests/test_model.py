from datetime import date, timedelta
import json

import duckdb
import pytest

from tailrisk.model import run_backtest


@pytest.fixture
def warehouse(tmp_path):
    """Minimal development history with explicit target and input dates."""
    path = tmp_path / "risk.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("""
            CREATE TABLE mart_features (
                source_sha256 VARCHAR,
                target_date DATE,
                latest_input_date DATE,
                actual_loss DOUBLE,
                last_loss DOUBLE,
                dispersion DOUBLE,
                vol_5 DOUBLE,
                vol_21 DOUBLE,
                vol_63 DOUBLE,
                hist DOUBLE,
                scaled DOUBLE
            )
        """)
        rows = []
        for year in range(2004, 2021):
            for month in range(1, 13):
                day = {1: 4, 12: 29}.get(month, 15)
                target = date(year, month, day)
                index = len(rows)
                pattern = (index % 9) / 8
                rows.append((
                    "fixture", target, target - timedelta(days=1), pattern - 0.25,
                    float(index % 7), 1.0, 0.6 + pattern, 0.5, 0.3, 0.49, 0.66,
                ))
        con.executemany(
            "INSERT INTO mart_features VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return path


def test_validation_is_repeatable_and_losses_can_be_recomputed(warehouse, tmp_path):
    report_path = tmp_path / "report" / "validation.json"
    report = run_backtest(warehouse, 2020, report_path=report_path)
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert run_backtest(warehouse, 2020) == report
    assert report["source_sha256"] == "fixture"
    validation = [m for m in report["metrics"] if m["period"] == "validation"]
    assert len(validation) == 3
    assert all(m["n_predictions"] == 72 for m in validation)
    assert report["validation_winner"] == min(
        validation, key=lambda m: (m["mean_pinball_loss"], m["model"])
    )["model"]
    with duckdb.connect(str(warehouse), read_only=True) as con:
        assert con.execute("SELECT COUNT(*) FROM model_runs").fetchone() == (1,)
        assert con.execute("SELECT COUNT(*) FROM fct_forecasts").fetchone() == (216,)
        invalid, = con.execute("""
            SELECT COUNT(*)
            FROM fct_forecasts
            WHERE breach != (actual_loss > forecast_loss)
               OR ABS(pinball_loss - GREATEST(
                    0.95 * (actual_loss - forecast_loss),
                    0.05 * (forecast_loss - actual_loss)
               )) > 1e-9
               OR latest_input_date >= target_date
               OR training_cutoff > latest_input_date
               OR (model = 'gradient_boosting' AND year(training_cutoff) >= year(target_date))
        """).fetchone()
        assert invalid == 0


def test_same_year_outcomes_cannot_influence_forecasts(warehouse):
    before = run_backtest(warehouse, 2020)
    with duckdb.connect(str(warehouse)) as con:
        con.execute("""
            UPDATE mart_features
            SET actual_loss = actual_loss + 1
            WHERE year(target_date) = 2020
        """)
    after = run_backtest(warehouse, 2020)
    assert before["run_id"] != after["run_id"]
    with duckdb.connect(str(warehouse), read_only=True) as con:
        comparison = """
            SELECT model, target_date, forecast_loss
            FROM fct_forecasts
            WHERE run_id = ? AND year(target_date) = 2020
            ORDER BY model, target_date
        """
        assert con.execute(comparison, [before["run_id"]]).fetchall() == con.execute(
            comparison, [after["run_id"]]
        ).fetchall()
        outcomes = """
            SELECT SUM(pinball_loss) FROM fct_forecasts
            WHERE run_id = ? AND year(target_date) = 2020
        """
        assert con.execute(outcomes, [before["run_id"]]).fetchone() != con.execute(
            outcomes, [after["run_id"]]
        ).fetchone()


def test_backtest_rejects_a_missing_evaluation_year(warehouse):
    with pytest.raises(ValueError, match="2021, 2022, 2023, 2024, 2025"):
        run_backtest(warehouse, 2025)
    with pytest.raises(ValueError, match="end year 2020 for validation or"):
        run_backtest(warehouse, 2024)


def test_backtest_rejects_a_partial_evaluation_year(warehouse):
    with duckdb.connect(str(warehouse)) as con:
        con.execute("DELETE FROM mart_features WHERE target_date = DATE '2020-12-29'")
    with pytest.raises(ValueError, match="span required calendar years 2020"):
        run_backtest(warehouse, 2020)

