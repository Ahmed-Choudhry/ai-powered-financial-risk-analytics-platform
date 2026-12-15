"""Public Community Cloud demo with synthetic data and local risk briefs."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from tailrisk.build import build_demo, source_revision
from tailrisk.dashboard import configure_page, render


@st.cache_resource(show_spinner="Building the sample portfolio and backtest…")
def prepare_demo(revision: str | None) -> tuple[TemporaryDirectory, Path]:
    # Keep the temporary directory alive while Streamlit shares the database among sessions.
    directory = TemporaryDirectory(prefix="tailrisk-hosted-")
    try:
        db_path = build_demo(Path(directory.name), revision=revision)
    except Exception:
        directory.cleanup()
        raise
    return directory, db_path


configure_page()
try:
    _, database_path = prepare_demo(source_revision())
except Exception:
    logging.getLogger(__name__).exception("Could not initialize the hosted demonstration")
    st.error("The demo could not prepare its sample data. Please try reloading.")
    st.stop()

render(database_path, enable_ai=False)
