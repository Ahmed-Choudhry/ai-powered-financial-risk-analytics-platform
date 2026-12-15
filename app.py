"""Streamlit entry point. Run from the repository root."""
import os
from pathlib import Path

from tailrisk.dashboard import configure_page, render

configure_page()
render(Path(os.environ.get("TAILRISK_DB", "data/tailrisk.duckdb")))
