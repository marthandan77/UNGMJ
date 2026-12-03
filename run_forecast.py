"""Scheduled point-in-time UNG forecast run with versioned external features."""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, time as local_time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ung_forecast.alpaca_news import fetch_news_features
from ung_forecast.context_data import (
    archive_context_snapshot,
    archive_storage_snapshot,
    combine_context_sources,
    fetch_cftc_positioning,
    fetch_eia_henry_hub_history,
    fetch_eia_storage,
)
from ung_forecast.feed_status import describe_context_feed, describe_price_feed, unavailable_feed
from ung_forecast.gloom_data import fetch_gloom_curve_features
from ung_forecast.ledger import ForecastLedger
from ung_forecast.market_features import quote_snapshot_features
from ung_forecast.options_data import fetch_option_features
from ung_forecast.outside_rth import build_current_outside_rth_snapshot, outside_rth_frame
from ung_forecast.paths import storage_root
from ung_forecast.providers import (
    fetch_alpaca_ung_daily,
    fetch_alpaca_ung_intraday,
    fetch_alpaca_ung_snapshot,
)
from ung_forecast.rolling import generate_rolling_forecasts
from ung_forecast.weights import compute_model_weights
from ung_forecast.features import market_vintage_frame


ET = ZoneInfo("America/New_York")


def _feed(source: str, status: str, *, latest_observation=None, latest_value=None,
          role: str, metadata: dict | None = None, note: str = "") -> dict:
    metadata = metadata or {}
    return {
        "source": source,
        "status": status,
        "latest_observation": latest_observation or "—",
        "latest_value": latest_value if latest_value is not None else "—",
        "available_at": metadata.get("available_at") or metadata.get("published_date") or "—",
        "retrieved_at": metadata.get("retrieved_at"),
        "rows": metadata.get("rows", metadata.get("contracts", 0)),
        "role": role,
        "source_url": metadata.get("source_url", ""),
        "note": note,
    }


def _numeric_features(values: dict) -> dict[str, float | None]:
    result = {}
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        try:
            number = float(value) if value is not None else None
            result[key] = number if number is not None and math.isfinite(number) else None
        except (TypeError, ValueError):
            continue
    return result


def _append_news_history(ledger: ForecastLedger, history: pd.DataFrame, metadata: dict) -> int:
    """Persist compact close-of-session news features; raw headlines stay a cache."""
    written = 0
    if history is None or history.empty:
        return written
    for session, values in history.iterrows():
        day = pd.Timestamp(session).date()
        available_at = datetime.combine(day, local_time(16, 0), tzinfo=ET).astimezone(timezone.utc)
        record = {
            "origin_session": day.isoformat(),
            "available_at": available_at.isoformat(),
            "source": "alpaca_news_point_in_time",
            "source_metadata": {key: metadata.get(key) for key in ("source_url", "content_sha256", "history_covered_from", "sentiment_method")},
            "feature_values": _numeric_features(values.to_dict()),
        }
        record["vintage_id"] = f"alpaca-news|{day.isoformat()}|close"
        written += int(ledger.append_market_vintage(record))
    return written


def main(progress=None) -> dict:
    def update_progress(fraction: float, description: str) -> None:
        if progress is not None:
            progress(fraction, desc=description)

    started = time.perf_counter()
    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        now_et = datetime.now(ET)
        slot_windows = ((local_time(7, 0), local_time(7, 25)), (local_time(8, 45), local_time(9, 5)))
        if not any(start <= now_et.time() <= end for start, end in slot_windows):
            print(f"Skipping non-study schedule at {now_et.isoformat()}")
            return

    update_progress(0.04, "Fetching UNG daily history from Alpaca")
    fetched = fetch_alpaca_ung_daily()
    origin_session = fetched.frame.index[-1].date().isoformat()
    scan_time = datetime.now(timezone.utc)
    ledger = ForecastLedger()
    data_feeds = [describe_price_feed("Alpaca UNG daily SIP", fetched, "UNG OHLCV and price features")]
    context_frames: list[pd.DataFrame] = []
    context_status: dict[str, str] = {}
    source_metadata: dict[str, dict] = {
        "alpaca_daily": {
            "source_url": fetched.snapshot.source_url,
            "retrieved_at": fetched.snapshot.retrieved_at.isoformat(),
            "content_sha256": fetched.snapshot.content_sha256,
            "rows": len(fetched.frame),
        }
    }

    update_progress(0.18, "Loading EIA and CFTC context")
    # Release-aware EIA storage and CFTC positioning remain independent feeds.
    for key, name, fetcher, value_columns, note in (
        ("eia_storage", "EIA weekly working gas storage", fetch_eia_storage,
         ("storage_bcf", "storage_change_bcf", "storage_vs_5y_bcf", "storage_vs_year_ago_bcf"),
         "The weekly release timestamp is estimated from the report schedule; workbook vintages are archived."),
        ("cftc_positioning", "CFTC natural-gas positioning", fetch_cftc_positioning,
         ("managed_money_net_pct_oi", "producer_merchant_net_pct_oi"),
         "Release timing is conservative and estimated; holiday-week vintages require review."),
    ):
        try:
            frame = fetcher()
            context_frames.append(frame)
            context_status[key] = "AVAILABLE"
            if key == "eia_storage":
                archive_storage_snapshot(frame)
            else:
                archive_context_snapshot(frame, key)
            data_feeds.append(describe_context_feed(
                name, frame, value_columns=value_columns,
                availability_note=note,
                source_url=frame.attrs.get("source_url") or (
                    "https://api.eia.gov/v2/natural-gas/stor/wkly/data/" if key == "eia_storage"
                    else "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm"
                ),
            ))
            source_metadata[key] = {
                "source_url": frame.attrs.get("source_url"),
                "latest_observation": str(frame.index[-1].date()),
                "available_at": str(frame.iloc[-1].get("available_at")),
                "rows": len(frame),
            }
        except Exception as exc:
            context_status[key] = f"UNAVAILABLE: {type(exc).__name__}"
            data_feeds.append(unavailable_feed(name, f"Fetch or validation failed ({type(exc).__name__})."))

    henry_hub = None
    try:
        henry_hub, henry_meta = fetch_eia_henry_hub_history()
        archive_context_snapshot(henry_hub, "eia_henry_hub")
        context_status["eia_henry_hub"] = "AVAILABLE"
        source_metadata["eia_henry_hub"] = henry_meta
        data_feeds.append(_feed(
            "EIA Henry Hub daily spot", "AVAILABLE",
            latest_observation=henry_meta["latest_observation"],
            latest_value=f"${henry_meta['latest_value']:.2f}/MMBtu",
            role="Lagged Henry Hub price and UNG/gas return features",
            metadata=henry_meta, note=henry_meta["availability_note"],
        ))
    except Exception as exc:
        context_status["eia_henry_hub"] = f"UNAVAILABLE: {type(exc).__name__}"
        data_feeds.append(unavailable_feed("EIA Henry Hub daily spot", f"Fetch or validation failed ({type(exc).__name__})."))

    # Preserve the two scheduled, 15-minute-delayed premarket feature vintages.
    outside_rth_status, outside_rth_slot = "UNAVAILABLE", None
    try:
        intraday = fetch_alpaca_ung_intraday()
        snapshot = build_current_outside_rth_snapshot(intraday.frame, fetched.frame)
        snapshot["retrieved_at"] = intraday.snapshot.retrieved_at.isoformat()
        snapshot["source_url"] = intraday.snapshot.source_url
        snapshot["content_sha256"] = intraday.snapshot.content_sha256
        ledger.append_outside_rth_feature(snapshot)
        outside_rth_slot = snapshot["snapshot_slot"]
        outside_rth_status = "AVAILABLE"
        slot_prefix = "mid" if outside_rth_slot == "mid" else "1h"
        data_feeds.append(_feed(
            "Alpaca UNG 1-minute extended-session SIP", "AVAILABLE",
            latest_observation=snapshot["target_session"],
            latest_value=f"{outside_rth_slot} premarket return {float(snapshot[f'ung_premarket_{slot_prefix}_return']):.3%}",
            role=f"{outside_rth_slot} premarket and previous after-hours feature group",
            metadata={"available_at": snapshot["available_at"], "retrieved_at": snapshot["retrieved_at"],
                      "source_url": snapshot["source_url"], "rows": len(intraday.frame)},
            note="15-minute delayed SIP bars; these are consolidated trades, not order-book quotes.",
        ))
        source_metadata["alpaca_intraday"] = {
            "source_url": intraday.snapshot.source_url,
            "retrieved_at": intraday.snapshot.retrieved_at.isoformat(),
            "content_sha256": intraday.snapshot.content_sha256,
            "snapshot_slot": outside_rth_slot,
        }
    except Exception as exc:
        data_feeds.append(unavailable_feed(
            "Alpaca UNG 1-minute extended-session SIP",
            f"Pre-open snapshot unavailable ({type(exc).__name__}).",
        ))
    outside_features = outside_rth_frame(ledger.outside_rth_features())
    current_day_et = datetime.now(ET).date()
    day_snapshots = [
        row for row in ledger.outside_rth_features()
        if str(row.get("target_session", "")) == current_day_et.isoformat()
    ]
    latest_outside = max(day_snapshots, key=lambda row: str(row.get("available_at", "")), default={})
    market_snapshot = {
        "last_close": float(fetched.frame.iloc[-1].close),
        "last_close_session": origin_session,
        "premarket_price": latest_outside.get("ung_premarket_1h_last_price", latest_outside.get("ung_premarket_mid_last_price")),
        "regular_session_price": None,
        "after_hours_price": latest_outside.get("ung_after_hours_last_price"),
        "current_market_price": None,
        "session_phase": "premarket" if latest_outside else "last_close",
        "as_of": latest_outside.get("available_at"),
        "bid": None, "ask": None, "quote_time": None,
    }

    # Current options/news/quote/curve feeds become point-in-time input rows.
    market_features: dict[str, float | None] = {}
    vintage_sources: dict[str, dict] = {}
    try:
        update_progress(0.56, "Fetching options, news, quotes, and the Gloom curve")
        option_features, option_meta = fetch_option_features(float(fetched.frame.iloc[-1].close))
        market_features.update(option_features)
        vintage_sources["alpaca_options"] = option_meta
        iv = option_features.get("options_atm_iv_7_14d")
        data_feeds.append(_feed(
            f"Alpaca UNG options ({option_meta.get('feed', 'indicative')})", "AVAILABLE",
            latest_observation=scan_time.isoformat(),
            latest_value=f"{option_meta.get('contracts', 0)} contracts; 7–14d ATM IV {iv:.3f}" if iv is not None else f"{option_meta.get('contracts', 0)} contracts; ATM IV unavailable",
            role="ATM implied volatility, skew, expected move and chain liquidity features",
            metadata=option_meta,
            note="Only the current chain is available; these point-in-time features accumulate from this migration forward.",
        ))
    except Exception as exc:
        data_feeds.append(unavailable_feed("Alpaca UNG options", f"Optional options feed unavailable ({type(exc).__name__}).", status="NOT_CONNECTED"))

    try:
        cache = storage_root() / "news" / "alpaca_news_cache.json"
        news_features, news_meta, news_history = fetch_news_features(
            sessions=fetched.frame.index, start_days=30, cache_path=cache,
        )
        market_features.update(news_features)
        vintage_sources["alpaca_news"] = news_meta
        historical_news_vintages = _append_news_history(ledger, news_history, news_meta)
        data_feeds.append(_feed(
            "Alpaca UNG news", "AVAILABLE",
            latest_observation=news_meta.get("available_through"),
            latest_value=f"{int(news_features.get('news_count_24h') or 0)} headlines in 24h",
            role="Headline frequency and transparent energy/news sentiment features",
            metadata={**news_meta, "available_at": news_meta.get("available_through"), "rows": news_meta.get("articles", 0)},
            note=f"15-minute publication buffer; compact daily history rows saved ({historical_news_vintages}). Sentiment is a keyword baseline.",
        ))
    except Exception as exc:
        data_feeds.append(unavailable_feed("Alpaca UNG news", f"Optional news feed unavailable ({type(exc).__name__}).", status="NOT_CONNECTED"))

    try:
        quote_snapshot = fetch_alpaca_ung_snapshot()
        quote_features = quote_snapshot_features(quote_snapshot, now=datetime.now(timezone.utc))
        latest_quote = quote_snapshot.get("latestQuote") or quote_snapshot.get("latest_quote") or {}
        latest_trade = quote_snapshot.get("latestTrade") or quote_snapshot.get("latest_trade") or {}
        bid, ask = latest_quote.get("bp", latest_quote.get("bid_price")), latest_quote.get("ap", latest_quote.get("ask_price"))
        market_snapshot.update({
            "bid": bid, "ask": ask,
            "quote_time": latest_quote.get("t", latest_quote.get("timestamp")),
        })
        current_quote_price = quote_features.get("snapshot_last_trade_price")
        if current_quote_price is None and quote_features.get("quote_age_minutes") is not None and bid is not None and ask is not None:
            current_quote_price = (float(bid) + float(ask)) / 2
        if current_quote_price is not None:
            market_snapshot["current_market_price"] = float(current_quote_price)
            market_snapshot["as_of"] = quote_features.get("snapshot_last_trade_at") or quote_features.get("snapshot_quote_at")
            local_now = datetime.now(ET).time()
            market_snapshot["session_phase"] = (
                "premarket" if local_time(4, 0) <= local_now < local_time(9, 30)
                else "regular_hours" if local_time(9, 30) <= local_now < local_time(16, 0)
                else "after-hours" if local_time(16, 0) <= local_now < local_time(20, 0)
                else "last_close"
            )
            if market_snapshot["session_phase"] == "premarket":
                market_snapshot["premarket_price"] = float(current_quote_price)
            elif market_snapshot["session_phase"] == "regular_hours":
                market_snapshot["regular_session_price"] = float(current_quote_price)
            elif market_snapshot["session_phase"] == "after-hours":
                market_snapshot["after_hours_price"] = float(current_quote_price)
        market_features.update({key: value for key, value in quote_features.items() if key in {
            "quote_spread_bps", "quote_size_imbalance", "last_trade_vs_mid_bps",
            "last_trade_size_log", "quote_age_minutes",
        }})
        quote_meta = quote_snapshot["_source_metadata"]
        vintage_sources["alpaca_quote"] = quote_meta
        trade = quote_features.get("snapshot_last_trade_price")
        data_feeds.append(_feed(
            "Alpaca delayed SIP quote/trade snapshot", "AVAILABLE",
            latest_observation=quote_features.get("snapshot_quote_at") or quote_features.get("snapshot_last_trade_at"),
            latest_value=f"${trade:.2f} last trade" if trade is not None else "Quote or trade stale; non-price features only",
            role="Fresh spread, size imbalance and trade-vs-mid model features",
            metadata={**quote_meta, "rows": 1},
            note="Quote and trade features are null when older than 20 minutes.",
        ))
    except Exception as exc:
        data_feeds.append(unavailable_feed("Alpaca delayed SIP quote/trade snapshot", f"Optional snapshot unavailable ({type(exc).__name__}).", status="NOT_CONNECTED"))

    try:
        curve_features, curve_meta = fetch_gloom_curve_features()
        market_features.update(curve_features)
        vintage_sources["gloom_ng_curve"] = curve_meta
        front = curve_features.get("ng_curve_front_price")
        data_feeds.append(_feed(
            "Gloom NYMEX Henry Hub futures curve", "AVAILABLE",
            latest_observation=curve_meta.get("curve_date") or scan_time.isoformat(),
            latest_value=f"{curve_meta.get('contracts', 0)} contracts; front ${front:.3f}/MMBtu" if front is not None else f"{curve_meta.get('contracts', 0)} contracts; front unavailable",
            role="Front/deferred curve slope, spreads, volume and open-interest features",
            metadata=curve_meta,
            note="Curve snapshots are stored as point-in-time vintages; history starts accumulating from this migration forward.",
        ))
    except Exception as exc:
        data_feeds.append(unavailable_feed("Gloom NYMEX Henry Hub futures curve", f"Optional curve unavailable ({type(exc).__name__}).", status="NOT_CONNECTED"))

    # Each prediction refers to the exact point-in-time feature vintage it used.
    feature_available_at = datetime.now(timezone.utc)
    input_vintage_id = f"{origin_session}|{feature_available_at.isoformat()}"
    market_record = {
        "vintage_id": input_vintage_id,
        "origin_session": origin_session,
        "available_at": feature_available_at.isoformat(),
        "source": "alpaca_gloom_eia_feature_vintage",
        "feature_values": _numeric_features(market_features),
        "source_metadata": {
            "alpaca_daily": source_metadata["alpaca_daily"],
            **vintage_sources,
            "alpaca_outside_rth": source_metadata.get("alpaca_intraday"),
            "eia_storage": source_metadata.get("eia_storage"),
            "cftc_positioning": source_metadata.get("cftc_positioning"),
            "eia_henry_hub": source_metadata.get("eia_henry_hub"),
        },
    }
    ledger.append_market_vintage(market_record)
    market_history = market_vintage_frame(ledger.market_vintages())

    data_feeds.extend([
        unavailable_feed("Market depth", "No order-book depth feed is configured for UNG.", status="NOT_CONNECTED"),
        unavailable_feed("Weather / LNG / production", "No timestamped source is configured for these inputs.", status="NOT_CONFIGURED"),
    ])
    context = combine_context_sources(context_frames)
    scored = ledger.score_matured(fetched.frame)
    update_progress(0.84, "Scoring matured forecasts and fitting HGB/DMA ranges")
    rows = generate_rolling_forecasts(
        fetched.frame, henry_hub=henry_hub, context=context,
        outside_rth=outside_features, market_vintages=market_history,
        input_vintage_id=input_vintage_id, ledger=ledger,
    )
    purge = ledger.purge()
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "trigger": "scheduled_run" if os.getenv("GITHUB_EVENT_NAME") == "schedule" else "manual_run",
        "status": "READY" if context_frames else "PROVISIONAL",
        "provider": fetched.snapshot.provider,
        "market_snapshot": market_snapshot,
        "latest_session": origin_session,
        "history_rows": len(fetched.frame),
        "forecasts": len(rows),
        "scored": scored,
        "ledger_forecasts": len(ledger.forecasts()),
        "ledger_outcomes": len(ledger.outcomes()),
        "learning_version": "ung-hgb-dma-enriched-v2",
        "input_vintage_id": input_vintage_id,
        "context": context_status,
        "outside_rth": outside_rth_status,
        "outside_rth_slot": outside_rth_slot,
        "market_vintages": len(ledger.market_vintages()),
        "data_feeds": data_feeds,
        "purge": purge,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "model_weights": compute_model_weights(ledger.outcomes()),
    }
    ledger.directory.mkdir(parents=True, exist_ok=True)
    (ledger.directory / "latest-run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)
    update_progress(1.0, "Forecast and journal updated")
    return report


if __name__ == "__main__":
    main()
