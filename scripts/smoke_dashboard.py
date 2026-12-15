"""Exercise the essential dashboard interactions with the generated demo DB."""

import os
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tailrisk.brief import BriefSelection, GEMINI_KEY_ENV, GEMINI_MODEL
from tailrisk.demo import write_demo_zip
from tailrisk.gemini_demo import DemoBriefs

hosted = "--hosted" in sys.argv[1:]
os.environ.pop(GEMINI_KEY_ENV, None)
if hosted:
    # The public deployment never sends requests, even if a key is present.
    os.environ[GEMINI_KEY_ENV] = "unused-in-hosted-mode"
    os.environ["TAILRISK_DB"] = str(ROOT / "data" / "unused-hosted-test.duckdb")
else:
    os.environ.setdefault("TAILRISK_DB", str(ROOT / "data" / "demo" / "tailrisk.duckdb"))


def assert_healthy(app: AppTest) -> None:
    assert not app.exception, [error.message for error in app.exception]
    assert not app.error, [error.value for error in app.error]


entrypoint = "streamlit_app.py" if hosted else "app.py"
app = AppTest.from_file(str(ROOT / entrypoint), default_timeout=120).run()
assert_healthy(app)
assert [tab.label for tab in app.tabs] == [
    "Portfolio", "Model comparison", "Daily replay", "Data quality"
]
html_blocks = [element.proto.body for element in app.get("html")]
assert any("AI-Powered Financial Risk Analytics Platform" in html and "Synthetic demo" in html
           for html in html_blocks)
assert any('aria-label="Model scores"' in html and "Breach rate" in html for html in html_blocks)
assert any(metric.label == "Return in window" for metric in app.metric)
assert any(metric.label == "Actual loss" for metric in app.metric)
assert any(metric.label == "Rows accepted" for metric in app.metric)
assert pd.Timestamp(app.selectbox(key="day-target").value).date() == date(2020, 3, 16)
assert len(app.get("plotly_chart")) >= 6

app.selectbox(key="forecast-period").select("holdout").run()
assert_healthy(app)
assert app.selectbox(key="forecast-period").value == "holdout"
app.selectbox(key="day-model").select("gradient_boosting").run()
assert_healthy(app)
assert app.selectbox(key="day-model").value == "gradient_boosting"
assert all(button.key != "ai-brief-button" for button in app.button)
assert any("Fact-based summary" in caption.value for caption in app.caption)

selection = BriefSelection(first="threshold", second="volatility")
if hosted:
    with TemporaryDirectory() as scratch:
        source_digest = sha256(write_demo_zip(Path(scratch) / "demo.zip").read_bytes()).hexdigest()
    with patch("tailrisk.gemini_demo.load_examples") as loader, patch("tailrisk.brief._ai_selection") as request:
        loader.return_value = DemoBriefs(
            model=GEMINI_MODEL,
            source_sha256=source_digest,
            selections={"2022-06-13": {"volatility_adjusted": selection}},
        )
        app.run()
        app.button(key="gemini-example-2022-06-13-volatility_adjusted").click().run()
        assert_healthy(app)
        assert pd.Timestamp(app.selectbox(key="day-target").value).date() == date(2022, 6, 13)
        assert app.selectbox(key="day-model").value == "volatility_adjusted"
        assert any("Gemini example" in caption.value for caption in app.caption)
        assert all(button.key != "ai-brief-button" for button in app.button)
        request.assert_not_called()
else:
    os.environ[GEMINI_KEY_ENV] = "mock-free-tier-key"
    with patch("tailrisk.brief._ai_selection", return_value=selection) as request:
        app.run()
        app.button(key="ai-brief-button").click().run()
        assert_healthy(app)
        assert any("Gemini-selected facts" in caption.value for caption in app.caption)
        request.assert_called_once()

print("Dashboard smoke passed through all four views and the Gemini brief controls.")
