"""Export a compact, public-safe snapshot for the Hugging Face static dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "ledger"
OUTPUT = ROOT / "data" / "public" / "forecast.json"


def read_json(path: Path, fallback: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def main() -> None:
    report = read_json(LEDGER / "latest-run.json", {})
    forecasts = read_jsonl(LEDGER / "forecasts.jsonl")
    outcomes = read_jsonl(LEDGER / "outcomes.jsonl")
    latest_origin = max((str(row.get("origin_session", "")) for row in forecasts), default="")
    current = [row for row in forecasts if str(row.get("origin_session", "")) == latest_origin]
    consensus = [row for row in current if row.get("model_name") == "dma_consensus"]
    selected = consensus or [
        row for row in current
        if row.get("model_name") in {"hist_gradient_boosting", "hgb_expert_price_volume"}
    ]
    selected.sort(key=lambda row: (int(row.get("horizon", 0) or 0), str(row.get("model_name", ""))))

    journal_model = "dma_consensus" if consensus else "hist_gradient_boosting"
    forecasts_by_id = {str(row.get("forecast_id", "")): row for row in forecasts}
    journal = []
    for outcome in outcomes:
        forecast = forecasts_by_id.get(str(outcome.get("forecast_id", "")), {})
        if outcome.get("model_name") != journal_model:
            continue
        if not outcome.get("learning_version"):
            continue
        journal.append({
            **outcome,
            "predicted_low": forecast.get("predicted_low"),
            "predicted_high": forecast.get("predicted_high"),
            "expected_close": forecast.get("expected_close"),
        })
    journal = journal[-100:]
    payload = {
        "schema_version": 1,
        "published_at": report.get("run_at"),
        "run": {
            key: report.get(key)
            for key in (
                "run_at", "trigger", "status", "provider", "latest_session", "history_rows",
                "forecasts", "scored", "ledger_forecasts", "ledger_outcomes", "learning_version",
                "context", "outside_rth", "data_feeds", "model_weights", "market_snapshot",
            )
            if key in report
        },
        "forecast_model": journal_model,
        "forecasts": selected,
        "journal": journal[-100:],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported {len(selected)} current forecasts and {len(journal[-100:])} journal rows to {OUTPUT}")


if __name__ == "__main__":
    main()
