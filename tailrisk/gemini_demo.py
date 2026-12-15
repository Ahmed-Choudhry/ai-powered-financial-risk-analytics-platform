"""Export approved Gemini fact selections for the public synthetic replay."""

import argparse
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from .brief import BriefSelection, GEMINI_MODEL, gemini_key, generate_brief
from .demo import DEMO_SOURCE

EXAMPLE_DAYS = ("2020-03-16", "2022-06-13", "2025-04-07")
EXAMPLE_MODEL = "volatility_adjusted"
EXAMPLES_PATH = Path(__file__).parents[1] / "docs" / "gemini-demo.json"


class DemoBriefs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["gemini-3.1-flash-lite"]
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    selections: dict[str, dict[str, BriefSelection]]

    def for_replay(self, source_sha256: str, day: str, model: str) -> BriefSelection | None:
        if source_sha256 != self.source_sha256:
            return None
        return self.selections.get(day, {}).get(model)


def load_examples() -> DemoBriefs | None:
    if not EXAMPLES_PATH.is_file():
        return None
    return DemoBriefs.model_validate_json(EXAMPLES_PATH.read_bytes())


def example_facts(db: Path) -> tuple[str, dict]:
    with duckdb.connect(str(db), read_only=True) as connection:
        snapshot = connection.execute("""
            select s.source_sha256 from source_snapshots s
            join active_snapshot a using (source_sha256)
            where s.source_url = ?
        """, [DEMO_SOURCE]).fetchone()
        if snapshot is None:
            raise ValueError("Build the synthetic demo database before exporting examples.")
        source_sha256 = snapshot[0]
        run = connection.execute("""
            select run_id from model_runs where source_sha256 = ?
            order by end_year desc, evaluated_at_utc desc limit 1
        """, [source_sha256]).fetchone()
        if run is None:
            raise ValueError("Build the synthetic backtest before exporting examples.")
        examples = {}
        for day in EXAMPLE_DAYS:
            forecast = connection.execute("""
                select f.actual_loss, f.forecast_loss, m.vol_21
                from fct_forecasts f join mart_features m using (source_sha256, target_date)
                where f.run_id = ? and f.target_date = ? and f.model = ?
            """, [run[0], day, EXAMPLE_MODEL]).fetchone()
            if forecast is None:
                raise ValueError(f"The synthetic backtest has no forecast for {day}.")
            contributions = dict(connection.execute("""
                select industry, loss_contribution from fct_contributions
                where source_sha256 = ? and trading_date = ?
            """, [source_sha256, day]).fetchall())
            actual, threshold, volatility = forecast
            examples[day] = {
                "target_date": day, "model": EXAMPLE_MODEL,
                "actual_loss": actual, "forecast_loss": threshold,
                "vol_21": volatility, "contributions": contributions,
            }
    return source_sha256, examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/demo/tailrisk.duckdb"))
    args = parser.parse_args()
    if not gemini_key():
        parser.error("Set TAILRISK_GEMINI_FREE_TIER_KEY from an unbilled project first.")
    source, examples = example_facts(args.db)
    selections = {}
    for day, facts in examples.items():
        result = generate_brief(facts, use_ai=True)
        if result["mode"] != "ai":
            parser.error(f"Gemini was unavailable for {day}. The examples file was left as-is.")
        first, second = result["fact_ids"]
        selections[day] = {EXAMPLE_MODEL: BriefSelection(first=first, second=second)}

    brief_set = DemoBriefs(model=GEMINI_MODEL, source_sha256=source, selections=selections)
    EXAMPLES_PATH.write_text(brief_set.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selections)} Gemini examples to {EXAMPLES_PATH}.")


if __name__ == "__main__":
    main()
