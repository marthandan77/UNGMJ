from ung_forecast.calibration import calibrate_range
from ung_forecast.versions import LEARNING_VERSION


def outcome(low=-1.0, high=2.0):
    return {"model_name": "dma_consensus", "horizon": 1, "low_error": low, "high_error": high,
            "range_contains_day": False, "range_contains_path": False,
            "learning_version": LEARNING_VERSION}


def test_calibration_waits_for_matured_history() -> None:
    forecast = {"model_name": "dma_consensus", "horizon": 1, "predicted_low": 10.0,
                "predicted_high": 12.0, "learning_version": LEARNING_VERSION}
    result = calibrate_range(forecast, [outcome()] * 2)
    assert result["calibration_status"] == "WARMING_UP"
    assert result["predicted_low"] == 10.0


def test_calibration_expands_bounds_from_matured_errors() -> None:
    forecast = {"model_name": "dma_consensus", "horizon": 1, "predicted_low": 10.0,
                "predicted_high": 12.0, "learning_version": LEARNING_VERSION}
    # Positive low error means the forecast low was too high; negative high
    # error means the forecast high was too low. Both bounds must widen.
    result = calibrate_range(forecast, [outcome(1.0, -2.0)] * 30)
    assert result["calibration_status"] == "ADAPTIVE_CONFORMAL"
    assert result["predicted_low"] < 10.0
    assert result["predicted_high"] > 12.0
