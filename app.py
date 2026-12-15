"""Streamlit entry point. Run from the repository root."""
import os
from pathlib import Path

from tailrisk.dashboard import render

render(Path(os.environ.get("TAILRISK_DB", "data/tailrisk.duckdb")))
