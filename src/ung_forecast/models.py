"""Individual forecasting models and scorecard primitives."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


@dataclass(frozen=True, slots=True)
class ModelForecast:
    model_name: str
    horizon: int
    target_session: str
    predicted_low: float
    expected_close: float
    predicted_high: float
    probability_up: float | None
    probability_status: str
    uncertainty: float


def _model(name: str, quantile: float | None = None) -> Pipeline:
    if name != "hist_gradient_boosting":
        raise ValueError(f"unknown model: {name}")
    estimator = HistGradientBoostingRegressor(
        loss="quantile" if quantile is not None else "squared_error",
        quantile=quantile, max_iter=70, learning_rate=0.04,
        max_leaf_nodes=15, l2_regularization=2.0, random_state=42,
    )
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    steps.append(("model", estimator))
    return Pipeline(steps)


def fit_individual_forecast(
    model_name: str, features: pd.DataFrame, targets: pd.DataFrame,
    *, reference_close: float, target_session: str, horizon: int, min_rows: int = 100,
    feature_columns: list[str] | None = None, expert_name: str | None = None,
) -> ModelForecast:
    joined = features.join(targets).dropna(subset=["forward_low_return", "forward_return", "forward_high_return"])
    candidates = feature_columns if feature_columns is not None else list(features.columns)
    # Data-source experts learn only from dates where their source really had
    # values. Historical missingness must not be filled from future-era medians.
    if expert_name and expert_name.startswith("hgb_expert_"):
        group_columns = [column for column in candidates if column in features]
        if group_columns:
            joined = joined.loc[joined[group_columns].notna().any(axis=1)]
    if len(joined) < min_rows:
        raise ValueError(f"{expert_name or model_name}: need {min_rows} rows, have {len(joined)}")
    usable_columns = [
        column for column in candidates
        if column in features and int(joined[column].notna().sum()) >= min_rows
    ]
    if not usable_columns:
        raise ValueError(f"{model_name}: no usable feature columns")
    x = joined[usable_columns]
    latest = features.iloc[[-1]][usable_columns]
    models = {}
    for key, target in (("low", "forward_low_return"), ("close", "forward_return"), ("high", "forward_high_return")):
        model = _model(model_name, 0.1 if key == "low" else 0.9 if key == "high" else None)
        model.fit(x, joined[target])
        models[key] = float(model.predict(latest)[0])
    low = max(0.01, reference_close * (1 + models["low"]))
    close = max(0.01, reference_close * (1 + models["close"]))
    high = max(0.01, reference_close * (1 + models["high"]))
    low, high = min(low, high), max(low, high)
    uncertainty = float(np.clip((high - low) / max(close, 1e-6), 0.0, 1.0))
    # Direction probability is assigned separately from matured, out-of-sample
    # forecast outcomes. In-sample residuals do not provide calibrated confidence.
    return ModelForecast(expert_name or model_name, horizon, target_session, low, close, high, 0.5, "WARMING_UP", uncertainty)


def score_forecast(forecast: dict, actual_low: float, actual_close: float, actual_high: float) -> dict[str, float | bool]:
    """Score one matured forecast without changing the original forecast record."""
    low_error = float(forecast["predicted_low"]) - actual_low
    close_error = float(forecast["expected_close"]) - actual_close
    high_error = float(forecast["predicted_high"]) - actual_high
    return {
        "low_error": low_error,
        "close_error": close_error,
        "high_error": high_error,
        "predicted_range_width": float(forecast["predicted_high"]) - float(forecast["predicted_low"]),
        "actual_range_width": actual_high - actual_low,
        "range_contains_close": bool(forecast["predicted_low"] <= actual_close <= forecast["predicted_high"]),
        "range_contains_day": bool(forecast["predicted_low"] <= actual_low and actual_high <= forecast["predicted_high"]),
    }


def walk_forward_evaluate(
    model_name: str, features: pd.DataFrame, targets: pd.DataFrame, *,
    horizon: int, min_train_rows: int = 100, step: int = 5,
) -> list[dict[str, float | str | int | bool]]:
    """Evaluate an individual model using expanding-window, future-blind forecasts."""
    joined = features.join(targets)
    rows: list[dict[str, float | str | int | bool]] = []
    for index in range(min_train_rows, len(joined), step):
        train_end = max(0, index - horizon)
        train_features = features.iloc[:train_end]
        train_targets = targets.iloc[:train_end]
        test = joined.iloc[index:index + step].dropna(
            subset=["forward_low_return", "forward_return", "forward_high_return"]
        )
        if test.empty:
            continue
        # Fit only on data strictly before the forecast block. The target rows at
        # the boundary are naturally excluded if their future horizon is incomplete.
        train = train_features.join(train_targets).dropna(
            subset=["forward_low_return", "forward_return", "forward_high_return"]
        )
        if len(train) < min_train_rows:
            continue
        usable = [column for column in features.columns if train[column].notna().any()]
        x = train[usable]
        models = {}
        for key, target in (("low", "forward_low_return"), ("close", "forward_return"), ("high", "forward_high_return")):
            model = _model(model_name, 0.1 if key == "low" else 0.9 if key == "high" else None)
            model.fit(x, train[target])
            models[key] = model
        predictions = {key: model.predict(features.loc[test.index, usable]) for key, model in models.items()}
        for position, timestamp in enumerate(test.index):
            reference = float(joined.loc[timestamp, "forward_return"])
            rows.append({
                "model_name": model_name,
                "horizon": horizon,
                "target_session": timestamp.isoformat(),
                "predicted_return": float(predictions["close"][position]),
                "actual_return": reference,
                "absolute_error": abs(float(predictions["close"][position]) - reference),
                "direction_correct": bool((predictions["close"][position] > 0) == (reference > 0)),
            })
    return rows
