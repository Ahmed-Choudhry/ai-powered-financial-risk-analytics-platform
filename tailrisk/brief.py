"""Generate a risk brief using auditable facts and approved sentence templates."""

import json
import math
import os
from collections.abc import Mapping
from datetime import date
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_KEY_ENV = "TAILRISK_GEMINI_FREE_TIER_KEY"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

INDUSTRY_LABELS = {
    "NoDur": "Consumer nondurables", "Durbl": "Consumer durables",
    "Manuf": "Manufacturing", "Enrgy": "Energy", "HiTec": "Technology",
    "Telcm": "Telecommunications", "Shops": "Wholesale and retail",
    "Hlth": "Health", "Utils": "Utilities", "Other": "Other industries",
}
MODEL_LABELS = {
    "historical": "historical",
    "volatility_adjusted": "volatility-adjusted",
    "gradient_boosting": "gradient-boosted",
}
FactID = Literal["threshold", "gap", "attribution", "volatility"]


class BriefSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first: FactID
    second: FactID


def _fact_sentences(facts: Mapping[str, Any]) -> tuple[dict[str, str], dict]:
    day = date.fromisoformat(str(facts["target_date"]))
    actual = float(facts["actual_loss"])
    forecast = float(facts["forecast_loss"])
    model = MODEL_LABELS[facts["model"]]
    if not all(math.isfinite(value) for value in (actual, forecast)):
        raise ValueError("Loss and forecast must be finite.")

    gap = actual - forecast
    comparison = "exceeded" if gap > 0 else "was below" if gap < 0 else "matched"
    outcome = (
        f"a loss of {actual:.2f}%" if actual > 0
        else f"a gain of {-actual:.2f}%" if actual < 0 else "a flat return"
    )
    sentences = {
        "threshold": (
            f"On {day:%B} {day.day}, {day:%Y}, the portfolio recorded {outcome}"
            f" and the observed loss {comparison} the {forecast:.2f}% {model}"
            " 95% VaR threshold."
        ),
        "gap": (
            f"The observed loss was {abs(gap):.2f} percentage points"
            f" {'above' if gap > 0 else 'below'} the forecast."
            if gap else "The observed loss equaled the forecast."
        ),
    }
    payload = {
        "target_date": day.isoformat(), "actual_loss": actual,
        "forecast_loss": forecast, "breach": gap > 0, "gap": gap, "model": facts["model"],
    }
    contributions = facts.get("contributions") or {}
    if isinstance(contributions, Mapping) and set(contributions) == set(INDUSTRY_LABELS):
        parsed = [(key, float(value)) for key, value in contributions.items()]
        if all(math.isfinite(value) for _, value in parsed) and math.isclose(
            math.fsum(value for _, value in parsed), actual, abs_tol=1e-6, rel_tol=0
        ):
            ranked = sorted(parsed, key=lambda item: (-item[1], item[0]))
            industry, value = ranked[0]
            if value > 0:
                leaders = [INDUSTRY_LABELS[key] for key, amount in ranked
                           if math.isclose(amount, value, rel_tol=0, abs_tol=1e-9)]
                subject = " and ".join(leaders) if len(leaders) < 3 else f"{len(leaders)} industries"
                verb = "contributed" if len(leaders) == 1 else "tied at"
                sentences["attribution"] = (
                    f"{subject} {verb} {value:.2f} percentage points"
                    " of portfolio loss."
                )
                payload["top_contributors"] = leaders
                payload["top_contribution"] = value
    vol = facts.get("vol_21")
    if vol is not None and math.isfinite(float(vol)) and float(vol) >= 0:
        sentences["volatility"] = f"Prior 21-session daily volatility was {float(vol):.2f}%."
        payload["vol_21"] = float(vol)
    return sentences, payload


def gemini_key() -> str:
    # Use only a key configured specifically for TailRisk's unbilled project.
    return os.environ.get(GEMINI_KEY_ENV, "").strip()


def _ai_selection(api_key: str, facts: dict, approved_ids: list[str]) -> BriefSelection:
    prompt = (
        "Choose two approved sentence IDs for a portfolio analyst. "
        "Use threshold first. Choose attribution for a breach if available. "
        "Otherwise choose a useful available second fact. Return only the structured selection.\n"
        + json.dumps({"facts": facts}, allow_nan=False)
    )
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string", "enum": ["threshold"]},
            "second": {"type": "string", "enum": [value for value in approved_ids if value != "threshold"]},
        },
        "required": ["first", "second"],
    }
    with httpx.Client(timeout=10, follow_redirects=False) as client:
        response = client.post(
            GEMINI_ENDPOINT,
            headers={"x-goog-api-key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                    "maxOutputTokens": 256,
                },
            },
        )
        response.raise_for_status()
        candidate = response.json()["candidates"][0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError("Gemini did not complete the fact selection.")
    parts = candidate["content"]["parts"]
    selection = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    return BriefSelection.model_validate_json(selection)


def _approved_selection(selection: BriefSelection, sentences: dict[str, str]) -> list[str]:
    if selection.first != "threshold" or selection.second not in sentences or (
        selection.second == selection.first
    ):
        raise ValueError("The selected facts are unavailable or repeated.")
    return [selection.first, selection.second]


def generate_brief(
    facts: dict, *, use_ai: bool = False, example_selection: BriefSelection | None = None,
) -> dict:
    """Return text, provenance, and whether the optional provider chose the scope."""
    try:
        sentences, payload = _fact_sentences(facts)
    except (KeyError, ValueError, TypeError, OverflowError):
        return {"text": "A verified forecast and outcome are required for this brief.",
                "mode": "fallback", "fact_ids": [], "facts": {}, "error": "invalid_facts"}
    second = next(fact_id for fact_id in ("attribution", "volatility", "gap") if fact_id in sentences)
    ids = ["threshold", second]
    mode = "fallback"
    error = None
    if example_selection is not None:
        try:
            ids = _approved_selection(example_selection, sentences)
            mode = "example"
        except ValueError:
            error = "invalid_example"
    elif use_ai:
        api_key = gemini_key()
        if not api_key:
            error = "missing_api_key"
        else:
            try:
                selection = _ai_selection(api_key, payload, list(sentences))
                ids = _approved_selection(selection, sentences)
                mode = "ai"
            except httpx.HTTPStatusError as failure:
                error = "quota" if failure.response.status_code == 429 else "provider_or_validation"
            except (httpx.RequestError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                error = "provider_or_validation"
    result = {"text": " ".join(sentences[fact_id] for fact_id in ids), "mode": mode,
              "fact_ids": ids, "facts": {fact_id: sentences[fact_id] for fact_id in ids}}
    if error:
        result["error"] = error
    return result
