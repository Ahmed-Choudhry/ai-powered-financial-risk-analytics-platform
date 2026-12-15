"""Command-line entry points for building, evaluating, and serving TailRisk."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _source_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _build(db: Path, data_dir: Path, source: Path | None, end_year: int,
           report: Path, *, source_url: str | None = None) -> dict:
    from .model import run_backtest
    from .pipeline import load_snapshot, transform

    metadata = load_snapshot(db, data_dir, source, source_url=source_url)
    print(json.dumps({"ingest": metadata}, default=str), flush=True)
    transform(db, data_dir)
    results = run_backtest(db, end_year=end_year, report_path=report,
                           source_revision=_source_revision())
    print(f"Backtest report written to {report}", flush=True)
    return results


def _serve(db: Path, host: str, port: int) -> int:
    if not db.is_file():
        raise FileNotFoundError(f"{db} is missing. Run the demo or build command first.")
    environment = os.environ.copy()
    environment["TAILRISK_DB"] = str(db)
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", host,
         "--server.port", str(port), "--server.headless", "true"],
        cwd=ROOT, env=environment,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Build and open the offline synthetic demo.")
    demo.add_argument("--data-dir", type=Path, default=ROOT / "data" / "demo")
    demo.add_argument("--no-serve", action="store_true", help="Build data and stop before serving.")
    build = commands.add_parser("build", help="Ingest real data and run the complete backtest.")
    build.add_argument("--data-dir", type=Path, default=ROOT / "data")
    build.add_argument("--zip", type=Path, help="Use a local copy of the French library ZIP.")
    build.add_argument("--end-year", type=int, choices=[2020, 2025], default=2025)
    serve = commands.add_parser("serve", help="Open the dashboard for an existing database.")
    serve.add_argument("--db", type=Path, default=ROOT / "data" / "tailrisk.duckdb")
    for command in (demo, serve):
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args.db.resolve(), args.host, args.port)

        data_dir = args.data_dir.resolve()
        db = data_dir / "tailrisk.duckdb"
        report = data_dir / "backtest.json"
        if args.command == "demo":
            from .demo import DEMO_SOURCE, write_demo_zip

            source = write_demo_zip(data_dir / "synthetic_market.zip")
            _build(db, data_dir, source, 2025, report, source_url=DEMO_SOURCE)
            if not args.no_serve:
                return _serve(db, args.host, args.port)
        else:
            _build(db, data_dir, args.zip.resolve() if args.zip else None, args.end_year, report)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"TailRisk: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
