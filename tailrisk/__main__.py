"""Command-line entry points for building, evaluating, and serving TailRisk."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .build import ROOT, build_demo, build_snapshot, source_revision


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
        if args.command == "demo":
            db = build_demo(data_dir, revision=source_revision())
            if not args.no_serve:
                return _serve(db, args.host, args.port)
        else:
            build_snapshot(
                data_dir, args.zip.resolve() if args.zip else None, args.end_year,
                revision=source_revision(),
            )
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"TailRisk: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
