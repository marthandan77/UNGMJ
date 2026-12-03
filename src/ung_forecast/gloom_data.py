"""Gloom NYMEX Henry Hub futures-curve snapshot features."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import urllib.parse
import urllib.request
from urllib.error import HTTPError

from .contracts import DataValidationError

URL = "https://api.gloom.sh/v1/futures/curves/NG"


def fetch_gloom_curve_features() -> tuple[dict, dict]:
    """Fetch current NG curve, returning missing features on no valid curve via caller."""
    key = (os.getenv("GLOOM_DATASETS_KEY") or os.getenv("GLOOM_API_KEY") or "").strip()
    if not key:
        raise DataValidationError("Set GLOOM_DATASETS_KEY (or GLOOM_API_KEY) in Space secrets.")
    url = URL + "?" + urllib.parse.urlencode({"include": "slope"})
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}",
        "Accept": "application/json", "User-Agent": "UNG-Range-Research/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            raw = response.read()
    except HTTPError as exc:
        raise DataValidationError(f"Gloom NG futures curve request failed: HTTP {exc.code}.") from exc
    try:
        payload = json.loads(raw)
        rows = [row for row in payload.get("data", []) if isinstance(row, dict) and _num(row.get("price", row.get("settlement"))) is not None]
        rows.sort(key=lambda row: str(row.get("expiration", "9999-12-31")))
    except (ValueError, TypeError) as exc:
        raise DataValidationError("Gloom NG curve response could not be parsed.") from exc
    prices = [_num(row.get("price", row.get("settlement"))) for row in rows]
    features = {
        "ng_curve_contract_count": float(len(rows)),
        "ng_curve_front_price": prices[0] if prices else None,
        "ng_curve_spread_1_2_pct": prices[1] / prices[0] - 1 if len(prices) > 1 and prices[0] else None,
        "ng_curve_spread_1_3_pct": prices[2] / prices[0] - 1 if len(prices) > 2 and prices[0] else None,
        "ng_curve_spread_1_6_pct": prices[5] / prices[0] - 1 if len(prices) > 5 and prices[0] else None,
        "ng_curve_front_volume_log": _log(row_value(rows[0], "volume")) if rows else None,
        "ng_curve_front_oi_log": _log(row_value(rows[0], "openInterest", "open_interest")) if rows else None,
        "ng_curve_front_percentile": _num(rows[0].get("percentile")) if rows else None,
    }
    meta = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "content_sha256": hashlib.sha256(raw).hexdigest(),
            "source_url": URL, "curve_date": (rows[0].get("asOf") or rows[0].get("settlementDate")) if rows else None,
            "contracts": len(rows), "delayed": payload.get("meta", {}).get("delayed")}
    return features, meta


def row_value(row, *keys):
    for key in keys:
        if row.get(key) is not None:
            return _num(row[key])
    return None


def _num(value):
    try:
        value = float(value)
        return value if value == value else None
    except (TypeError, ValueError):
        return None


def _log(value):
    import math
    return math.log1p(value) if value is not None and value >= 0 else None
