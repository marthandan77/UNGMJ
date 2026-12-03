"""Point-in-time features and rolling five-session targets."""
from __future__ import annotations

import numpy as np
import pandas as pd


FORECAST_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "momentum": ("return_1", "return_3", "return_5", "return_10", "return_20", "rsi_14"),
    "volatility_range": ("range_5", "range_10", "range_20", "realized_vol_5", "realized_vol_10", "realized_vol_20", "atr_14_pct"),
    "trend": ("price_vs_ema_5", "price_vs_ema_10", "price_vs_ema_20", "price_vs_ema_50"),
    "volume": ("volume_ratio_20", "volume_zscore_20", "daily_dollar_volume", "daily_vwap_deviation", "trade_count_ratio_20", "trade_count_zscore_20"),
    "gas_context": ("henry_hub", "henry_hub_return_1", "ung_gas_spread_1", "storage_bcf", "storage_change_bcf", "storage_vs_5y_bcf", "storage_vs_year_ago_bcf", "managed_money_net_pct_oi", "producer_merchant_net_pct_oi"),
    "gloom_curve": ("ng_curve_front_price", "ng_curve_front_return_1", "ng_curve_front_return_5", "ng_curve_spread_1_2_pct", "ng_curve_spread_1_3_pct", "ng_curve_spread_1_6_pct", "ng_curve_front_volume_log", "ng_curve_front_oi_log", "ng_curve_front_percentile", "ng_curve_contract_count"),
    "alpaca_options": ("options_atm_iv_7_14d", "options_atm_iv_15_45d", "options_put_call_iv_skew", "options_expected_move_7d", "options_chain_contract_count", "options_median_spread_bps"),
    "alpaca_news": ("news_count_24h", "news_count_72h", "news_sentiment_24h", "news_sentiment_72h", "news_negative_share_72h", "news_energy_count_72h"),
    "quote_context": ("quote_spread_bps", "quote_size_imbalance", "last_trade_vs_mid_bps", "last_trade_size_log", "quote_age_minutes"),
    "outside_rth_mid": ("ung_after_hours_return", "ung_after_hours_range_pct", "ung_after_hours_volume_ratio", "ung_after_hours_trade_count_ratio", "ung_after_hours_vwap_deviation", "ung_premarket_mid_return", "ung_premarket_mid_range_pct", "ung_premarket_mid_volume_ratio", "ung_premarket_mid_trade_count_ratio", "ung_premarket_mid_vwap_deviation"),
    "outside_rth_1h": ("ung_after_hours_return", "ung_after_hours_range_pct", "ung_after_hours_volume_ratio", "ung_after_hours_trade_count_ratio", "ung_after_hours_vwap_deviation", "ung_premarket_1h_return", "ung_premarket_1h_range_pct", "ung_premarket_1h_volume_ratio", "ung_premarket_1h_trade_count_ratio", "ung_premarket_1h_vwap_deviation"),
}


def forecast_expert_columns(features: pd.DataFrame, *, min_observations: int = 100) -> dict[str, list[str]]:
    """Return a dense-history baseline and sufficiently matured data-group experts.

    New point-in-time feeds must not be median-imputed across years in which they
    did not exist. They are excluded from the baseline and only enter their own
    expert once enough actual observations have accumulated.
    """
    sparse_groups = {
        "gloom_curve", "alpaca_options", "alpaca_news", "quote_context",
        "outside_rth_mid", "outside_rth_1h",
    }
    sparse_columns = {column for group in sparse_groups for column in FORECAST_FEATURE_GROUPS[group]}
    dense = [
        column for column in features.columns
        if column not in sparse_columns and int(features[column].notna().sum()) >= min_observations
    ]
    groups = {"hist_gradient_boosting": dense}
    for name, columns in FORECAST_FEATURE_GROUPS.items():
        available = [column for column in columns if column in features.columns and features[column].notna().any()]
        observation_count = int(features[available].notna().any(axis=1).sum()) if available else 0
        latest_has_group_data = bool(available and features.iloc[-1][available].notna().any())
        if available and observation_count >= min_observations and latest_has_group_data:
            groups[f"hgb_expert_{name}"] = available
    return groups


def market_vintage_frame(records: list[dict]) -> pd.DataFrame:
    """Build training rows from archived as-of feature snapshots, latest per origin."""
    selected: dict[str, dict] = {}
    for row in sorted(records, key=lambda item: str(item.get("available_at", ""))):
        origin = str(row.get("origin_session", ""))
        values = row.get("feature_values")
        if origin and isinstance(values, dict):
            selected[origin] = values
    if not selected:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="session"))
    ordered = sorted(selected.items())
    front_prices = [pd.to_numeric(pd.Series([values.get("ng_curve_front_price")]), errors="coerce").iloc[0]
                    for _, values in ordered]
    front = pd.Series(front_prices, dtype="float64")
    returns_1 = front.pct_change(1)
    returns_5 = front.pct_change(5)
    for index, (_, values) in enumerate(ordered):
        values["ng_curve_front_return_1"] = returns_1.iloc[index]
        values["ng_curve_front_return_5"] = returns_5.iloc[index]
    frame = pd.DataFrame.from_dict(dict(ordered), orient="index")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="session")
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index()
    return frame.loc[:, [column for column in frame.columns if frame[column].notna().any()]]


def build_features(
    ung: pd.DataFrame,
    henry_hub: pd.Series | pd.DataFrame | None = None,
    context: pd.DataFrame | None = None,
    outside_rth: pd.DataFrame | None = None,
    market_vintages: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build features using data available on each UNG session only."""
    df = ung.copy().sort_index()
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)
    for window in (1, 3, 5, 10, 20):
        out[f"return_{window}"] = close.pct_change(window)
    for window in (5, 10, 20):
        out[f"range_{window}"] = (high.rolling(window).max() - low.rolling(window).min()) / close
        out[f"realized_vol_{window}"] = close.pct_change().rolling(window).std() * np.sqrt(252)
    for window in (5, 10, 20, 50):
        ema = close.ewm(span=window, adjust=False).mean()
        out[f"price_vs_ema_{window}"] = close / ema - 1.0
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + gain / loss))
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    out["atr_14_pct"] = tr.rolling(14).mean() / close
    out["volume_ratio_20"] = volume / volume.rolling(20).mean()
    out["volume_zscore_20"] = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    out["daily_dollar_volume"] = close * volume
    if "vwap" in df:
        out["daily_vwap_deviation"] = close / pd.to_numeric(df["vwap"], errors="coerce") - 1.0
    if "trade_count" in df:
        trades = pd.to_numeric(df["trade_count"], errors="coerce")
        out["trade_count_ratio_20"] = trades / trades.rolling(20).mean()
        out["trade_count_zscore_20"] = (trades - trades.rolling(20).mean()) / trades.rolling(20).std()
    if henry_hub is not None:
        gas = henry_hub.squeeze().rename("henry_hub")
        # EIA's historical workbook has no observation-level publication times.
        # Lag one UNG session to avoid using a same-day value before publication.
        gas = gas.reindex(out.index).ffill().shift(1)
        out["henry_hub"] = gas
        out["henry_hub_return_1"] = gas.pct_change()
        out["ung_gas_spread_1"] = out["return_1"] - out["henry_hub_return_1"]
    if outside_rth is not None and not outside_rth.empty:
        external = outside_rth.copy()
        if not isinstance(external.index, pd.DatetimeIndex):
            raise ValueError("outside_rth feature index must be a DatetimeIndex")
        if external.index.tz is not None:
            external.index = external.index.tz_convert(None)
        external.index = external.index.normalize()
        if external.index.has_duplicates:
            raise ValueError("outside_rth features contain duplicate origin sessions")
        out = out.join(external, how="left")
    if market_vintages is not None and not market_vintages.empty:
        external = market_vintages.copy()
        if not isinstance(external.index, pd.DatetimeIndex):
            raise ValueError("market_vintages index must be a DatetimeIndex")
        if external.index.tz is not None:
            external.index = external.index.tz_convert(None)
        external.index = external.index.normalize()
        if external.index.has_duplicates:
            raise ValueError("market_vintages contain duplicate origin sessions")
        out = out.join(external, how="left")
    if context is not None:
        if "available_at" not in context.columns:
            raise ValueError("context must contain available_at")
        context_columns = (
            "storage_bcf", "storage_change_bcf", "storage_vs_5y_bcf", "storage_vs_year_ago_bcf",
            "managed_money_net_pct_oi", "producer_merchant_net_pct_oi",
        )
        for column in context_columns:
            if column not in context:
                continue
            # Align each feed independently. A shared as-of join can replace an
            # EIA value with a CFTC row whose EIA field is null (and vice versa).
            available = context.sort_index()[["available_at", column]].dropna(
                subset=["available_at", column]
            ).copy()
            available["available_at"] = pd.to_datetime(
                available["available_at"], utc=True
            ).dt.tz_convert(None)
            available = available.sort_values("available_at", kind="stable").drop_duplicates(
                "available_at", keep="last"
            )
            left = pd.DataFrame({"session": pd.to_datetime(out.index)}).sort_values("session")
            merged = pd.merge_asof(
                left, available, left_on="session", right_on="available_at", direction="backward"
            )
            out[column] = merged[column].to_numpy()
    return out.replace([np.inf, -np.inf], np.nan)


def build_forward_targets(ung: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Create future targets; rows near the end remain NaN until outcomes mature."""
    if horizon not in (1, 2, 3, 4, 5):
        raise ValueError("horizon must be between 1 and 5")
    close = ung["close"]
    future_close = close.shift(-horizon)
    future_low = ung["low"].shift(-1).rolling(horizon, min_periods=horizon).min().shift(-(horizon - 1))
    future_high = ung["high"].shift(-1).rolling(horizon, min_periods=horizon).max().shift(-(horizon - 1))
    return pd.DataFrame({
        "forward_return": future_close / close - 1,
        "forward_low_return": future_low / close - 1,
        "forward_high_return": future_high / close - 1,
    }, index=ung.index)
