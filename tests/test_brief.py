from datetime import date, timedelta

import pytest

from tailrisk import brief


def example(actual=3.0, forecast=2.0):
    contributions = dict.fromkeys(brief.INDUSTRY_LABELS, 0.0)
    contributions["Enrgy"] = actual
    return {"target_date": "2020-03-16", "actual_loss": actual, "forecast_loss": forecast,
            "model": "historical", "contributions": contributions, "vol_21": 1.3}


@pytest.mark.parametrize("i", range(24))
def test_offline_brief_reconciles_curated_facts(i):
    actual = ((i % 6) - 2) * 1.15
    forecast = (i % 4) * 1.15
    facts = example(actual, forecast)
    facts["target_date"] = (date(2020, 3, 2) + timedelta(days=i)).isoformat()
    if i % 5 == 0:
        del facts["contributions"]
    if i % 5 == 1:
        facts["contributions"]["HiTec"] = actual / 2
        facts["contributions"]["Enrgy"] = actual / 2
    if i % 5 == 2:
        facts["contributions"]["Enrgy"] += 50
    if i % 7 == 0:
        del facts["vol_21"]
    result = brief.generate_brief(facts)
    assert result["mode"] == "fallback"
    assert result["fact_ids"][0] == "threshold"
    assert len(result["fact_ids"]) == 2
    if actual == 0:
        assert "flat return" in result["facts"]["threshold"]
    else:
        assert f"{abs(actual):.2f}%" in result["facts"]["threshold"]
    assert f"the {forecast:.2f}%" in result["text"]
    expected = "exceeded" if actual > forecast else "was below" if actual < forecast else "matched"
    assert expected in result["facts"]["threshold"]
    if "attribution" in result["facts"]:
        assert i % 5 not in (0, 2) and actual > 0
        if i % 5 == 1:
            assert "Energy and Technology tied" in result["facts"]["attribution"]


def test_valid_ai_selection_has_only_deterministic_sentences(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-for-unit-test")
    monkeypatch.setattr(brief, "_ai_selection", lambda facts, ids: brief.BriefSelection(
        first="threshold", second="volatility"
    ))
    result = brief.generate_brief(example(), use_ai=True)
    assert result["mode"] == "ai"
    assert result["fact_ids"] == ["threshold", "volatility"]
    assert "1.30%" in result["text"]


def test_invalid_ai_choice_falls_back(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-for-unit-test")
    monkeypatch.setattr(brief, "_ai_selection", lambda facts, ids: brief.BriefSelection(
        first="threshold", second="attribution"
    ))
    result = brief.generate_brief(example(-1.0), use_ai=True)
    assert result["mode"] == "fallback"
    assert result["error"] == "provider_or_validation"
    assert "attribution" not in result["fact_ids"]


def test_missing_key_and_missing_facts(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert brief.generate_brief(example(), use_ai=True)["error"] == "missing_api_key"
    assert brief.generate_brief({})["error"] == "invalid_facts"
