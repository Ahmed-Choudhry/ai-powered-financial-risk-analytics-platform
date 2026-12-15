"""Load versioned industry returns into DuckDB and build the dbt marts."""

from __future__ import annotations

from csv import reader
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import duckdb
import pandas as pd


SOURCE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/10_Industry_Portfolios_daily_CSV.zip"
)
INDUSTRIES = ("NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other")
PROJECT_DIR = Path(__file__).resolve().parents[1] / "warehouse"

CATALOG_SQL = """
create sequence if not exists snapshot_sequence;
create table if not exists source_snapshots (
    source_sha256 varchar primary key,
    snapshot_order bigint not null default nextval('snapshot_sequence'),
    retrieved_at timestamptz not null default current_timestamp,
    source_url varchar not null,
    first_date date not null,
    last_date date not null,
    row_count bigint not null,
    rejected_days bigint not null,
    revised_days bigint not null,
    added_days bigint not null,
    removed_days bigint not null,
    source_path varchar not null,
    parquet_path varchar not null
);
create view if not exists active_snapshot as
select source_sha256
from source_snapshots
order by snapshot_order desc
limit 1;
create table if not exists raw_industry_returns (
    source_sha256 varchar not null,
    trading_date date not null,
    industry varchar not null,
    return_pct double not null,
    primary key (source_sha256, trading_date, industry)
);
create table if not exists rejected_returns_days (
    source_sha256 varchar not null,
    trading_date date not null,
    reason varchar not null,
    primary key (source_sha256, trading_date)
);
create table if not exists snapshot_changes (
    source_sha256 varchar not null,
    previous_sha256 varchar,
    trading_date date not null,
    change_type varchar not null
        check (change_type in ('added', 'removed', 'revised')),
    primary key (source_sha256, trading_date)
);
create table if not exists warehouse_runs (
    source_sha256 varchar not null,
    transformed_at timestamptz not null default current_timestamp
);
"""

# Complete dates only enter raw_industry_returns, so a whole date is added,
# removed, or compared across all ten industries.
CHANGES_SQL = """
insert into snapshot_changes
with previous as (
    select trading_date, industry, return_pct
    from raw_industry_returns
    where source_sha256 = ?
),
daily_changes as (
    select coalesce(old.trading_date, new.trading_date) as trading_date,
        case
            when bool_and(old.trading_date is null) then 'added'
            when bool_and(new.trading_date is null) then 'removed'
            when bool_or(old.return_pct is distinct from new.return_pct) then 'revised'
        end as change_type
    from previous as old
    full outer join incoming_returns as new using (trading_date, industry)
    group by 1
)
select ?, ?, trading_date, change_type
from daily_changes
where change_type is not null;
"""


@dataclass(frozen=True)
class ParsedReturns:
    returns: list[tuple[date, str, float]]
    rejected: list[tuple[date, str]]


def parse_returns(blob: bytes) -> ParsedReturns:
    """Read the first daily value-weighted block and reject incomplete dates."""
    try:
        with ZipFile(BytesIO(blob)) as archive:
            members = [item for item in archive.namelist() if item.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError("Expected exactly one CSV member in the source ZIP.")
            lines = archive.read(members[0]).decode("latin-1").splitlines()
    except BadZipFile as exc:
        raise ValueError("The industry return download was not a valid ZIP file.") from exc

    marker = "Average Value Weighted Returns -- Daily"
    matching = [index for index, line in enumerate(lines) if line.strip() == marker]
    if len(matching) != 1:
        raise ValueError("Expected one daily value-weighted returns section.")
    rows = reader(lines[matching[0] + 1 :], skipinitialspace=True)
    header = next(rows, [])
    if not header or header[0].strip() or tuple(column.strip() for column in header[1:]) != INDUSTRIES:
        raise ValueError("The industry return header changed.")

    returns = []
    rejected = []
    seen = set()
    for row in rows:
        if not row or not any(value.strip() for value in row):
            break
        if len(row) != len(INDUSTRIES) + 1:
            raise ValueError(f"Unexpected number of fields in source row {row[0]!r}.")
        date_text = row[0].strip()
        if len(date_text) != 8 or not date_text.isascii() or not date_text.isdigit():
            raise ValueError(f"Invalid source date {date_text!r}.")
        trading_date = datetime.strptime(date_text, "%Y%m%d").date()
        if trading_date in seen:
            raise ValueError(f"Duplicate source date {trading_date}.")
        seen.add(trading_date)
        values = [float(value) if value.strip() else None for value in row[1:]]
        missing = [
            industry
            for industry, value in zip(INDUSTRIES, values, strict=True)
            if value is None or value in {-99.99, -999}
        ]
        if any(
            value is not None and value != -999 and (not isfinite(value) or value < -100)
            for value in values
        ):
            raise ValueError(f"Invalid return on {trading_date}.")
        if missing:
            rejected.append((trading_date, "Missing return for " + ", ".join(missing)))
            continue
        returns.extend(
            (trading_date, industry, value)
            for industry, value in zip(INDUSTRIES, values, strict=True)
        )
    if not returns:
        raise ValueError("The source file contains no complete trading dates.")
    return ParsedReturns(returns, rejected)


def _metadata(connection: duckdb.DuckDBPyConnection, digest: str, status: str) -> dict:
    cursor = connection.execute(
        "select * exclude (snapshot_order) from source_snapshots where source_sha256 = ?",
        [digest],
    )
    names = [column[0] for column in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True), status=status)


def _write_snapshot_files(
    connection: duckdb.DuckDBPyConnection, raw_path: Path, parquet_path: Path, blob: bytes
) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    raw_temp = raw_path.with_suffix(f".{uuid4().hex}.tmp")
    parquet_temp = parquet_path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        raw_temp.write_bytes(blob)
        connection.sql(
            """
            select source_sha256, trading_date, industry, return_pct
            from parsed_returns order by trading_date, industry
            """
        ).write_parquet(str(parquet_temp), compression="zstd")
        os.replace(raw_temp, raw_path)
        os.replace(parquet_temp, parquet_path)
    finally:
        raw_temp.unlink(missing_ok=True)
        parquet_temp.unlink(missing_ok=True)


def load_snapshot(
    db_path: Path, data_dir: Path, zip_path: Path | None = None, *, source_url: str | None = None
) -> dict:
    """Ingest a complete source file once and retain prior versions by SHA-256."""
    if zip_path is None:
        with urlopen(SOURCE_URL, timeout=45) as response:
            blob = response.read()
    else:
        blob = Path(zip_path).read_bytes()
    digest = sha256(blob).hexdigest()
    db_path = Path(db_path).resolve()
    data_dir = Path(data_dir).resolve()
    raw_path = data_dir / "raw" / f"{digest}.zip"
    parquet_path = data_dir / "parquet" / f"{digest}.parquet"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as connection:
        connection.execute(CATALOG_SQL)
        if connection.execute(
            "select 1 from source_snapshots where source_sha256 = ?", [digest]
        ).fetchone():
            return _metadata(connection, digest, "unchanged")

        parsed = parse_returns(blob)
        frame = pd.DataFrame(
            parsed.returns, columns=["trading_date", "industry", "return_pct"]
        )
        frame.insert(0, "source_sha256", digest)
        connection.register("parsed_returns", frame)
        _write_snapshot_files(connection, raw_path, parquet_path, blob)
        connection.from_parquet(str(parquet_path)).create_view("incoming_returns")
        connection.begin()
        try:
            previous = connection.execute("select source_sha256 from active_snapshot").fetchone()
            previous_digest = previous[0] if previous else None
            connection.execute(CHANGES_SQL, [previous_digest, digest, previous_digest])
            changes = dict(
                connection.execute(
                    """
                    select change_type, count(*) from snapshot_changes
                    where source_sha256 = ? group by 1
                    """,
                    [digest],
                ).fetchall()
            )
            connection.execute("insert into raw_industry_returns select * from incoming_returns")
            if parsed.rejected:
                connection.executemany(
                    "insert into rejected_returns_days values (?, ?, ?)",
                    [(digest, trading_date, reason) for trading_date, reason in parsed.rejected],
                )
            connection.execute(
                """
                insert into source_snapshots (
                    source_sha256, source_url, first_date, last_date, row_count,
                    rejected_days, revised_days, added_days, removed_days, source_path, parquet_path
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    digest,
                    source_url or SOURCE_URL,
                    frame["trading_date"].min(),
                    frame["trading_date"].max(),
                    len(frame),
                    len(parsed.rejected),
                    changes.get("revised", 0),
                    changes.get("added", 0),
                    changes.get("removed", 0),
                    str(raw_path),
                    str(parquet_path),
                ],
            )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        return _metadata(connection, digest, "loaded")


def transform(db_path: Path, data_dir: Path) -> None:
    """Build and test the warehouse models with the installed dbt CLI."""
    db_path = Path(db_path).resolve()
    data_dir = Path(data_dir).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Ingest an industry snapshot before building {db_path}.")
    with duckdb.connect(str(db_path), read_only=True) as connection:
        active = connection.execute("select source_sha256 from active_snapshot").fetchone()
    if active is None:
        raise ValueError("Ingest an industry snapshot before building the warehouse.")
    env = dict(
        os.environ,
        TAILRISK_DB=str(db_path),
        DBT_TARGET_PATH=str(data_dir / "dbt" / "target"),
        DBT_LOG_PATH=str(data_dir / "dbt" / "logs"),
        DBT_SEND_ANONYMOUS_USAGE_STATS="false",
        PYTHONUTF8="1",
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from dbt.cli.main import cli; cli()",
            "build",
            "--project-dir",
            str(PROJECT_DIR),
            "--profiles-dir",
            str(PROJECT_DIR),
        ],
        env=env,
        check=True,
    )
    with duckdb.connect(str(db_path)) as connection:
        connection.execute(
            "insert into warehouse_runs (source_sha256) values (?)", [active[0]]
        )
