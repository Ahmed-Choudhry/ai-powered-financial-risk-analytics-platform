"""Exercise the essential dashboard interactions with the generated demo DB."""

import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
hosted = "--hosted" in sys.argv[1:]
if hosted:
    # Cloud mode must remain API-free even if an OpenAI key is present.
    os.environ["OPENAI_API_KEY"] = "unused-hosted-test-key"
    os.environ["TAILRISK_DB"] = str(ROOT / "data" / "unused-hosted-test.duckdb")
else:
    os.environ.setdefault("TAILRISK_DB", str(ROOT / "data" / "demo" / "tailrisk.duckdb"))
    os.environ.pop("OPENAI_API_KEY", None)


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
assert any("TailRisk Lab" in html and "Synthetic demo" in html for html in html_blocks)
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
if hosted:
    assert all(button.key != "ai-brief-button" for button in app.button)
    assert any("Fact-based summary" in caption.value for caption in app.caption)
    print("Hosted smoke passed with a freshly built demo database and no provider controls.")
else:
    app.button(key="ai-brief-button").click().run()
    assert_healthy(app)
    assert any("AI brief was unavailable" in caption.value for caption in app.caption)
    print("Dashboard smoke passed through all four views, model selection, and AI fallback.")
