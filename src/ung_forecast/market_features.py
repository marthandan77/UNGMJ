"""Point-in-time feature helpers for live Alpaca quote snapshots."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def quote_snapshot_features(snapshot: dict[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    """Summarize a fresh latest quote/trade; stale fields stay missing."""
    now = now or datetime.now(timezone.utc)
    quote = snapshot.get("latestQuote") or snapshot.get("latest_quote") or {}
    trade = snapshot.get("latestTrade") or snapshot.get("latest_trade") or {}
    bid, ask = _number(quote.get("bp", quote.get("bid_price"))), _number(quote.get("ap", quote.get("ask_price")))
    bid_size, ask_size = _number(quote.get("bs", quote.get("bid_size"))), _number(quote.get("as", quote.get("ask_size")))
    stamp = quote.get("t") or quote.get("timestamp")
    age = None
    if stamp:
        try:
            quoted_at = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if quoted_at.tzinfo is None:
                quoted_at = quoted_at.replace(tzinfo=timezone.utc)
            age = (now.astimezone(timezone.utc) - quoted_at.astimezone(timezone.utc)).total_seconds() / 60
        except ValueError:
            age = None
    fresh = age is not None and 0 <= age <= 20
    mid = (bid + ask) / 2 if fresh and bid is not None and ask is not None and ask >= bid and bid > 0 else None
    spread = (ask - bid) / mid * 10_000 if mid else None
    imbalance = ((bid_size - ask_size) / (bid_size + ask_size)
                 if mid and bid_size is not None and ask_size is not None and bid_size + ask_size > 0 else None)
    trade_price = _number(trade.get("p", trade.get("price")))
    trade_time = trade.get("t") or trade.get("timestamp")
    trade_age = None
    if trade_time:
        try:
            traded_at = datetime.fromisoformat(str(trade_time).replace("Z", "+00:00"))
            if traded_at.tzinfo is None:
                traded_at = traded_at.replace(tzinfo=timezone.utc)
            trade_age = (now.astimezone(timezone.utc) - traded_at.astimezone(timezone.utc)).total_seconds() / 60
        except ValueError:
            pass
    trade_fresh = trade_age is not None and 0 <= trade_age <= 20
    trade_size = _number(trade.get("s", trade.get("size")))
    return {
        "quote_spread_bps": spread,
        "quote_size_imbalance": imbalance,
        "last_trade_vs_mid_bps": (trade_price / mid - 1) * 10_000 if trade_fresh and trade_price and mid else None,
        "last_trade_size_log": math.log1p(trade_size) if trade_fresh and trade_size is not None and trade_size >= 0 else None,
        "quote_age_minutes": age if fresh else None,
        "snapshot_last_trade_price": trade_price if trade_fresh else None,
        "snapshot_last_trade_at": trade_time if trade_fresh else None,
        "snapshot_bid": bid if fresh else None,
        "snapshot_ask": ask if fresh else None,
        "snapshot_quote_at": stamp if fresh else None,
    }
