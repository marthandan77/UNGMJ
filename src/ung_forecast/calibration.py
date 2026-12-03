"""Horizon-specific online adaptive calibration for joint daily ranges."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .versions import LEARNING_VERSION


def _adaptive_miscoverage(rows: list[dict[str, Any]], target: float, learning_rate: float) -> float:
    """Replay the ACI level updates from matured outcomes in time order."""
    alpha = target
    for row in rows:
        covered = bool(row.get("range_contains_path", row.get("range_contains_day", False)))
        error = 0.0 if covered else 1.0
        # A miss lowers alpha, which raises the residual quantile and widens
        # the next interval. Sustained coverage does the reverse.
        alpha += learning_rate * (target - error)
        alpha = min(0.50, max(0.01, alpha))
    return alpha


def calibrate_range(
    forecast: dict[str, Any], outcomes: list[dict[str, Any]], *,
    minimum: int = 20, target_coverage: float = 0.90,
    learning_rate: float = 0.02, window: int = 60,
) -> dict[str, Any]:
    """Adjust joint low/high range margins with online, horizon-specific ACI.

    Each horizon is calibrated independently from matured outcomes for the
    same forecast. Errors are replayed chronologically so a miss on a five-day
    forecast affects the five-day calibration only after that forecast matures.
    """
    rows = [
        row for row in outcomes
        if row.get("model_name") == forecast.get("model_name")
        and row.get("learning_version") == forecast.get("learning_version") == LEARNING_VERSION
        and int(row.get("horizon", -1)) == int(forecast.get("horizon", -2))
        and "low_error" in row and "high_error" in row
    ]
    rows.sort(key=lambda row: (str(row.get("target_session", "")), str(row.get("scored_at", ""))))
    unique_rows: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row.get("target_session", row.get("scored_at", len(unique_rows))))
        unique_rows[key] = row
    rows = list(unique_rows.values())
    result = dict(forecast)
    result["calibration_sample_count"] = len(rows)
    result["calibration_target_coverage"] = target_coverage
    if len(rows) < minimum:
        result["calibration_status"] = "WARMING_UP"
        result["calibration_miscoverage"] = 1.0 - target_coverage
        return result

    alpha = _adaptive_miscoverage(rows, 1.0 - target_coverage, learning_rate)
    recent = rows[-window:]
    joint_misses = sorted(max(
        max(float(row["low_error"]), 0.0),
        max(-float(row["high_error"]), 0.0),
    ) for row in recent)
    quantile_index = min(len(recent) - 1, max(0, math.ceil((len(recent) + 1) * (1.0 - alpha)) - 1))
    lower_expansion = upper_expansion = joint_misses[quantile_index]
    result["predicted_low"] = max(0.01, float(result["predicted_low"]) - lower_expansion)
    result["predicted_high"] = max(
        result["predicted_low"], float(result["predicted_high"]) + upper_expansion
    )
    result["calibration_status"] = "ADAPTIVE_CONFORMAL"
    result["calibration_miscoverage"] = alpha
    result["calibration_lower_expansion"] = lower_expansion
    result["calibration_upper_expansion"] = upper_expansion
    result["calibration_recent_coverage"] = sum(
        bool(row.get("range_contains_path", row.get("range_contains_day", False))) for row in recent
    ) / len(recent)
    return result


def calibrate_direction(
    forecast: dict[str, Any], outcomes: list[dict[str, Any]], *,
    minimum: int = 30, window: int = 200,
) -> dict[str, Any]:
    """Calibrate direction from prior matured forecasts, never in-sample fit residuals."""
    rows = [
        row for row in outcomes
        if row.get("model_name") == forecast.get("model_name")
        and row.get("learning_version") == forecast.get("learning_version") == LEARNING_VERSION
        and int(row.get("horizon", -1)) == int(forecast.get("horizon", -2))
        and row.get("predicted_return") is not None
        and row.get("actual_return") is not None
    ]
    rows.sort(key=lambda row: (str(row.get("target_session", "")), str(row.get("scored_at", ""))))
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique[str(row.get("target_session", row.get("scored_at", len(unique))))] = row
    rows = list(unique.values())[-window:]
    result = dict(forecast)
    result["direction_calibration_samples"] = len(rows)
    if len(rows) < minimum:
        result["probability_up"] = None
        result["probability_status"] = "WARMING_UP"
        return result
    x = np.asarray([float(row["predicted_return"]) for row in rows], dtype=float).reshape(-1, 1)
    y = np.asarray([float(row["actual_return"]) > 0 for row in rows], dtype=int)
    if min(int((y == 0).sum()), int((y == 1).sum())) < 5:
        result["probability_up"] = None
        result["probability_status"] = "INSUFFICIENT_DIRECTION_CLASSES"
        return result
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
    model.fit(x, y)
    current_return = (float(forecast["expected_close"]) / max(float(forecast["reference_close"]), 1e-12)) - 1.0
    result["probability_up"] = float(model.predict_proba([[current_return]])[0, 1])
    result["probability_status"] = "CALIBRATED_OUT_OF_SAMPLE"
    return result
