"""Snapshot validation and no-lookahead checks using synthetic returns."""

from datetime import date, timedelta
from io import BytesIO
from math import sin
from zipfile import ZipFile

import duckdb
import pytest

from tailrisk.pipeline import INDUSTRIES, load_snapshot, parse_returns, transform


def _zip(returns):
    header = "," + ",".join(INDUSTRIES)
    content = "\n".join(
        [
            "Synthetic pipeline test",
            "",
            "  Average Value Weighted Returns -- Daily",
            header,
            *[f"{trading_date:%Y%m%d}," + ",".join(map(str, values)) for trading_date, values in returns],
            "",
            "  Average Equal Weighted Returns -- Daily",
            header,
            "20000103," + ",".join(["999"] * 10),
        ]
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("industries.csv", content)
    return buffer.getvalue()


def test_parse_rejects_incomplete_dates_and_duplicates():
    start = date(2000, 1, 3)
    incomplete = date(2000, 1, 4)
    valid = (start, [1.2] * 10)
    rejected = (incomplete, ["", -99.99, -999, *([1.2] * 7)])
    parsed = parse_returns(_zip([valid, rejected]))
    assert len(parsed.returns) == 10
    assert parsed.returns[0] == (start, "NoDur", 1.2)
    assert parsed.rejected == [(incomplete, "Missing return for NoDur, Durbl, Manuf")]
    with pytest.raises(ValueError, match="Duplicate source date"):
        parse_returns(_zip([valid, valid]))


def test_ingest_is_repeatable_and_audits_date_revisions(tmp_path):
    data_dir = tmp_path / "data"
    database = data_dir / "warehouse.duckdb"
    source = tmp_path / "industries.zip"
    first, second, third = (date(2000, 1, day) for day in (3, 4, 5))
    source.write_bytes(_zip([(first, [1.0] * 10), (second, [1.0] * 10)]))
    original = load_snapshot(database, data_dir, source, source_url="synthetic://test")
    assert original["status"] == "loaded"
    assert original["row_count"] == 20
    assert original["added_days"] == 2
    assert load_snapshot(database, data_dir, source)["status"] == "unchanged"
    source.write_bytes(_zip([(second, [2.0] * 10), (third, [3.0] * 10)]))
    edited = load_snapshot(database, data_dir, source)
    assert (edited["added_days"], edited["revised_days"], edited["removed_days"]) == (1, 1, 1)
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute("select source_sha256 from active_snapshot").fetchone() == (
            edited["source_sha256"],
        )
        assert connection.execute("select count(*) from raw_industry_returns").fetchone() == (40,)
        assert connection.execute(
            "select count(*) from read_parquet(?)", [original["parquet_path"]]
        ).fetchone() == (20,)


def test_features_do_not_use_target_or_future_returns(tmp_path):
    data_dir = tmp_path / "data"
    database = data_dir / "warehouse.duckdb"
    source = tmp_path / "industries.zip"
    start = date(2000, 1, 3)
    observed = [
        (
            start + timedelta(days=index),
            [sin(index * 0.17) + industry * 0.05 for industry in range(10)],
        )
        for index in range(360)
    ]
    selected = observed[310][0]

    def build(rows):
        source.write_bytes(_zip(rows))
        load_snapshot(database, data_dir, source)
        transform(database, data_dir)
        with duckdb.connect(str(database), read_only=True) as connection:
            coverage = connection.execute(
                """
                select count(*) from warehouse_runs
                inner join active_snapshot using (source_sha256)
                """
            ).fetchone()
            assert coverage == (1,)
            return connection.execute(
                """
                select target_date, latest_input_date, last_loss, dispersion,
                    vol_5, vol_21, vol_63, hist, scaled, actual_loss
                from mart_features where target_date <= ? order by target_date
                """,
                [selected],
            ).fetchall()

    original = build(observed)
    revised = build(
        [
            (trading_date, values if trading_date < selected else [value + 12 for value in values])
            for trading_date, values in observed
        ]
    )
    assert original[0][0] == observed[273][0]
    assert len(original) == len(revised) == 38
    for old, new in zip(original, revised, strict=True):
        assert old[:2] == new[:2]
        assert old[2:-1] == pytest.approx(new[2:-1], abs=1e-12)
    assert original[-1][-1] - revised[-1][-1] == pytest.approx(12)
