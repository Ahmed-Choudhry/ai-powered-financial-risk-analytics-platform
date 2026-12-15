"""Build a dashboard database with the same pipeline for local and hosted runs."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def source_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def build_snapshot(data_dir: Path, source: Path | None, end_year: int, *,
                   source_url: str | None = None, revision: str | None = None) -> Path:
    from .model import run_backtest
    from .pipeline import load_snapshot, transform

    db = data_dir / "tailrisk.duckdb"
    report = data_dir / "backtest.json"
    metadata = load_snapshot(db, data_dir, source, source_url=source_url)
    print(json.dumps({"ingest": metadata}, default=str), flush=True)
    transform(db, data_dir)
    run_backtest(db, end_year=end_year, report_path=report, source_revision=revision)
    print(f"Backtest report written to {report}", flush=True)
    return db


def build_demo(data_dir: Path, *, revision: str | None = None) -> Path:
    from .demo import DEMO_SOURCE, write_demo_zip

    source = write_demo_zip(data_dir / "synthetic_market.zip")
    return build_snapshot(data_dir, source, 2025, source_url=DEMO_SOURCE, revision=revision)
