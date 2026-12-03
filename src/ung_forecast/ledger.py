"""Append-only forecast and outcome ledgers."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .models import score_forecast
from .paths import ledger_root
from .versions import LEARNING_VERSION, TARGET_DEFINITION

LEDGER_DATA_BUDGET_BYTES = 8 * 1024 * 1024


class ForecastLedger:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else ledger_root()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.forecasts_path = self.directory / "forecasts.jsonl"
        self.outcomes_path = self.directory / "outcomes.jsonl"
        self.outside_rth_path = self.directory / "outside-rth-features.jsonl"
        self.market_vintages_path = self.directory / "market-vintages.jsonl"
        self.model_vintages_path = self.directory / "model-feature-vintages.jsonl"
        self.legacy_forecasts_path = self.directory / "archive" / "legacy-forecasts.jsonl"
        self.legacy_outcomes_path = self.directory / "archive" / "legacy-outcomes.jsonl"
        self._forecasts_cache: list[dict[str, Any]] | None = None
        self._outcomes_cache: list[dict[str, Any]] | None = None
        self._outside_rth_cache: list[dict[str, Any]] | None = None
        self._market_vintages_cache: list[dict[str, Any]] | None = None
        self._model_vintages_cache: list[dict[str, Any]] | None = None

    def _read(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")

    def forecasts(self) -> list[dict[str, Any]]:
        if self._forecasts_cache is None:
            self._forecasts_cache = self._read(self.forecasts_path)
        return self._forecasts_cache

    def outcomes(self) -> list[dict[str, Any]]:
        if self._outcomes_cache is None:
            self._outcomes_cache = self._read(self.outcomes_path)
        return self._outcomes_cache

    def outside_rth_features(self) -> list[dict[str, Any]]:
        if self._outside_rth_cache is None:
            self._outside_rth_cache = self._read(self.outside_rth_path)
        return self._outside_rth_cache

    def market_vintages(self) -> list[dict[str, Any]]:
        if self._market_vintages_cache is None:
            self._market_vintages_cache = self._read(self.market_vintages_path)
        return self._market_vintages_cache

    def model_vintages(self) -> list[dict[str, Any]]:
        if self._model_vintages_cache is None:
            self._model_vintages_cache = self._read(self.model_vintages_path)
        return self._model_vintages_cache

    def append_model_vintage(self, record: dict[str, Any]) -> bool:
        """Persist the aligned model input vector once for a forecast origin."""
        existing = {str(row.get("input_vintage_id")) for row in self.model_vintages()}
        vintage_id = str(record.get("input_vintage_id", ""))
        if not vintage_id or vintage_id in existing:
            return False
        saved = dict(record)
        with self.model_vintages_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(saved, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        self.model_vintages().append(saved)
        return True

    def append_market_vintage(self, record: dict[str, Any]) -> bool:
        """Keep one compact, timestamped ML feature vintage per scan."""
        existing = {str(row.get("vintage_id")) for row in self.market_vintages()}
        vintage_id = str(record.get("vintage_id") or f"{record.get('origin_session')}|{record.get('available_at')}")
        if vintage_id in existing:
            return False
        saved = {**record, "vintage_id": vintage_id}
        with self.market_vintages_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(saved, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        self.market_vintages().append(saved)
        return True

    def append_outside_rth_feature(self, record: dict[str, Any]) -> bool:
        """Persist each scheduled premarket snapshot once per target session and slot."""
        existing = {
            (str(row["target_session"]), str(row.get("snapshot_slot", "one_hour")))
            for row in self.outside_rth_features()
            if row.get("source") == "alpaca_sip_1m_extended"
        }
        key = (str(record["target_session"]), str(record.get("snapshot_slot", "one_hour")))
        if key in existing:
            return False
        with self.outside_rth_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        self.outside_rth_features().append(record)
        return True

    def append_forecast(self, record: dict[str, Any]) -> bool:
        """Append once by forecast_id; return False for an existing vintage."""
        existing = {str(row["forecast_id"]) for row in self.forecasts()}
        if str(record["forecast_id"]) in existing:
            return False
        with self.forecasts_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        self.forecasts().append(record)
        return True

    def score_matured(self, bars: pd.DataFrame) -> int:
        """Score each forecast once when its target session exists in completed bars."""
        existing = {str(row["forecast_id"]) for row in self.outcomes()}
        rows: list[dict[str, Any]] = []
        for forecast in self.forecasts():
            forecast_id = str(forecast["forecast_id"])
            target = pd.Timestamp(forecast["target_session"]).normalize()
            if forecast_id in existing or target not in bars.index:
                continue
            actual = bars.loc[target]
            if forecast.get("target_definition") == TARGET_DEFINITION:
                origin = pd.Timestamp(forecast["origin_session"]).normalize()
                path = bars.loc[(bars.index > origin) & (bars.index <= target)]
                if path.empty:
                    continue
                actual_low, actual_high = float(path.low.min()), float(path.high.max())
            else:
                actual_low, actual_high = float(actual.low), float(actual.high)
            result = score_forecast(forecast, actual_low, float(actual.close), actual_high)
            rows.append({
                "forecast_id": forecast_id,
                "scored_at": datetime.now(timezone.utc).isoformat(),
                "target_session": target.date().isoformat(),
                "model_name": forecast["model_name"],
                "horizon": forecast["horizon"],
                "reference_close": float(forecast.get("reference_close", 1.0)),
                "learning_version": forecast.get("learning_version"),
                "target_definition": forecast.get("target_definition", "legacy_target_semantics"),
                "scoring_basis": "path_through_target" if forecast.get("target_definition") == TARGET_DEFINITION else "target_session",
                "actual_low": actual_low,
                "actual_high": actual_high,
                "actual_close": float(actual.close),
                "predicted_return": float(forecast["expected_close"]) / max(float(forecast.get("reference_close", 1.0)), 1e-12) - 1.0,
                "actual_return": float(actual.close) / max(float(forecast.get("reference_close", 1.0)), 1e-12) - 1.0,
                "range_contains_path": bool(
                    float(forecast["predicted_low"]) <= actual_low
                    and actual_high <= float(forecast["predicted_high"])
                ),
                **result,
            })
        if rows:
            with self.outcomes_path.open("a", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
            self.outcomes().extend(rows)
        return len(rows)

    def purge(
        self, *, max_age_days: int = 365, keep_per_model: int = 400,
        max_outside_rth_records: int = 1200,
    ) -> dict[str, int]:
        """Bound tracked learning data; do not create duplicate monthly archives."""
        cutoff = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(days=max_age_days)

        def retain(rows: list[dict[str, Any]], date_keys: tuple[str, ...]) -> list[dict[str, Any]]:
            groups: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                groups.setdefault(str(row.get("model_name", "unknown")), []).append(row)
            kept: list[dict[str, Any]] = []
            for group in groups.values():
                recent = []
                for row in group:
                    value = next((row.get(key) for key in date_keys if row.get(key)), None)
                    try:
                        if value and pd.Timestamp(value).tz_localize(None) >= cutoff:
                            recent.append(row)
                    except (TypeError, ValueError):
                        recent.append(row)
                kept.extend(recent[-keep_per_model:])
            return kept

        forecasts, outcomes = self.forecasts(), self.outcomes()
        original_forecast_count, original_outcome_count = len(forecasts), len(outcomes)
        supported = lambda row: row.get("learning_version") == LEARNING_VERSION and (
            row.get("model_name") in {"hist_gradient_boosting", "dma_consensus"}
            or str(row.get("model_name", "")).startswith("hgb_expert_")
        )
        unsupported_forecasts = [row for row in forecasts if not supported(row)]
        unsupported_outcomes = [row for row in outcomes if not supported(row)]

        def archive_rows(path: Path, rows: list[dict[str, Any]]) -> None:
            if not rows:
                return
            archived = {str(row.get("forecast_id")): row for row in self._read(path)}
            archived.update({str(row.get("forecast_id")): row for row in rows})
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_jsonl(path, list(archived.values()))

        # Preserve historical challenger records before removing them from the
        # active HGB/DMA ledger. They must not silently disappear or train DMA.
        archive_rows(self.legacy_forecasts_path, unsupported_forecasts)
        archive_rows(self.legacy_outcomes_path, unsupported_outcomes)
        forecasts = [row for row in forecasts if supported(row)]
        outcomes = [row for row in outcomes if supported(row)]
        kept_forecasts = retain(forecasts, ("issued_at", "target_session"))
        kept_outcomes = retain(outcomes, ("scored_at", "target_session"))
        for path, rows in ((self.forecasts_path, kept_forecasts), (self.outcomes_path, kept_outcomes)):
            self._write_jsonl(path, rows)
        outside_rows = self.outside_rth_features()
        eligible_outside = [
            row for row in outside_rows
            if row.get("source") == "alpaca_sip_1m_extended"
        ][-max_outside_rth_records:]
        self._write_jsonl(self.outside_rth_path, eligible_outside)
        self._forecasts_cache, self._outcomes_cache = kept_forecasts, kept_outcomes
        self._outside_rth_cache = eligible_outside
        market_rows = self.market_vintages()
        eligible_market = market_rows[-max_outside_rth_records:]
        self._write_jsonl(self.market_vintages_path, eligible_market)
        self._market_vintages_cache = eligible_market
        model_rows = self.model_vintages()
        eligible_model = model_rows[-max_outside_rth_records:]
        self._write_jsonl(self.model_vintages_path, eligible_model)
        self._model_vintages_cache = eligible_model
        ledger_bytes = sum(
            path.stat().st_size for path in self.directory.rglob("*")
            if path.is_file() and path.suffix in {".json", ".jsonl"}
        )
        if ledger_bytes > LEDGER_DATA_BUDGET_BYTES:
            raise RuntimeError(
                f"tracked learning data is {ledger_bytes} bytes, above the 8 MiB ledger budget"
            )
        return {
            "forecasts_removed": original_forecast_count - len(kept_forecasts),
            "outcomes_removed": original_outcome_count - len(kept_outcomes),
            "outside_rth_removed": len(outside_rows) - len(eligible_outside),
            "market_vintages_removed": len(market_rows) - len(eligible_market),
            "model_vintages_removed": len(model_rows) - len(eligible_model),
            "ledger_bytes": ledger_bytes,
        }
