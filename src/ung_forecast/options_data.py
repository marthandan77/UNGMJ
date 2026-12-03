"""Alpaca UNG option-chain features for point-in-time model inputs."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import urllib.parse
import urllib.request
from urllib.error import HTTPError

from .contracts import DataValidationError
from .providers import _alpaca_credentials


URL = "https://data.alpaca.markets/v1beta1/options/snapshots/UNG"


def fetch_option_features(reference_price: float) -> tuple[dict, dict]:
    """Fetch current chain snapshots and summarize liquid, near-term IV context.

    Alpaca's indicative feed is the default for accounts without OPRA entitlement;
    it is a derived/delayed feed and is explicitly recorded in provenance.
    """
    key, secret, _ = _alpaca_credentials()
    feed = os.getenv("ALPACA_OPTIONS_FEED", "indicative").strip().lower()
    if feed not in {"indicative", "opra"}:
        raise DataValidationError("ALPACA_OPTIONS_FEED must be 'indicative' or 'opra'.")
    today = datetime.now(timezone.utc).date()
    params = {
        "feed": feed, "limit": "1000", "expiration_date_gte": (today + timedelta(days=1)).isoformat(),
        "expiration_date_lte": (today + timedelta(days=45)).isoformat(),
        "strike_price_gte": f"{reference_price * 0.8:.2f}",
        "strike_price_lte": f"{reference_price * 1.2:.2f}",
    }
    rows, digest = [], hashlib.sha256()
    token = None
    pages = 0
    truncated = False
    while True:
        query = dict(params)
        if token:
            query["page_token"] = token
        request = urllib.request.Request(URL + "?" + urllib.parse.urlencode(query), headers={
            "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json", "User-Agent": "UNG-Range-Research/1.0",
        })
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                raw = response.read()
        except HTTPError as exc:
            raise DataValidationError(f"Alpaca options request failed: HTTP {exc.code} ({feed} feed).") from exc
        payload = json.loads(raw)
        pages += 1
        digest.update(raw)
        snapshots = payload.get("snapshots", {})
        for symbol, item in snapshots.items():
            details = item.get("greeks") or {}
            iv = item.get("implied_volatility")
            if iv is None:
                iv = item.get("impliedVolatility")
            quote = item.get("latest_quote") or item.get("latestQuote") or {}
            expiration, right, strike = _parse_option_symbol(symbol)
            if expiration is None:
                continue
            dte = (expiration - today).days
            delta = _num(details.get("delta"))
            spread = None
            bid, ask = _num(quote.get("bp", quote.get("bid_price"))), _num(quote.get("ap", quote.get("ask_price")))
            if bid is not None and ask is not None and bid > 0 and ask >= bid:
                spread = (ask - bid) / ((ask + bid) / 2) * 10000
            if iv is not None:
                rows.append({"iv": _num(iv), "dte": dte, "right": right, "delta": delta, "spread": spread})
        token = payload.get("next_page_token")
        if not token:
            break
        # A few pages cover the liquid near-term chain needed for summary IV
        # features without paging through every distant strike and expiry.
        if pages >= 3:
            truncated = True
            break
    valid = [r for r in rows if r["iv"] is not None and r["iv"] > 0]
    def median(values):
        values = sorted(v for v in values if v is not None)
        if not values:
            return None
        m = len(values) // 2
        return values[m] if len(values) % 2 else (values[m - 1] + values[m]) / 2
    def atm(low, high, right=None):
        sample = [r["iv"] for r in valid if low <= r["dte"] <= high and
                  (right is None or r["right"] == right) and
                  (r["delta"] is None or 0.4 <= abs(r["delta"]) <= 0.6)]
        return median(sample)
    short_iv = atm(7, 14)
    medium_iv = atm(15, 45)
    puts = [r["iv"] for r in valid if 7 <= r["dte"] <= 45 and r["right"] == "P" and
            r["delta"] is not None and 0.2 <= abs(r["delta"]) <= 0.4]
    calls = [r["iv"] for r in valid if 7 <= r["dte"] <= 45 and r["right"] == "C" and
             r["delta"] is not None and 0.2 <= abs(r["delta"]) <= 0.4]
    features = {
        "options_atm_iv_7_14d": short_iv,
        "options_atm_iv_15_45d": medium_iv,
        "options_put_call_iv_skew": (median(puts) - median(calls)) if puts and calls else None,
        "options_expected_move_7d": (short_iv * (7 / 365) ** 0.5) if short_iv else None,
        "options_chain_contract_count": float(len(valid)),
        "options_median_spread_bps": median([r["spread"] for r in valid]),
    }
    metadata = {"feed": feed, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "content_sha256": digest.hexdigest(), "source_url": URL,
                "contracts": len(valid), "pages": pages, "backfill_truncated": truncated}
    return features, metadata


def _num(value):
    try:
        result = float(value)
        return result if result == result else None
    except (TypeError, ValueError):
        return None


def _parse_option_symbol(symbol):
    # OSI suffix: YYMMDD, C/P, strike in thousandths.
    import re
    match = re.search(r"(\d{6})([CP])(\d{8})$", symbol)
    if not match:
        return None, None, None
    try:
        return datetime.strptime(match.group(1), "%y%m%d").date(), match.group(2), int(match.group(3)) / 1000
    except ValueError:
        return None, None, None
