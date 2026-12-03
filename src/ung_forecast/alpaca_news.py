"""Point-in-time UNG headline counts and transparent lexicon sentiment features."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import urllib.parse
import urllib.request
from urllib.error import HTTPError

from .contracts import DataValidationError
from .providers import _alpaca_credentials

URL = "https://data.alpaca.markets/v1beta1/news"
POSITIVE = {"surge", "higher", "increase", "surplus", "bullish", "growth", "strong", "rise", "rises", "gain", "gains", "up"}
NEGATIVE = {"drop", "lower", "decrease", "shortage", "bearish", "freeze", "freezing", "storm", "disruption", "outage", "fall", "falls", "loss", "losses", "down"}
ENERGY = {"natural gas", "lng", "pipeline", "storage", "eia", "henry hub", "heating", "weather", "freeze", "hurricane", "production", "export", "supply", "demand"}


def fetch_news_features(*, sessions=None, start_days: int = 30, retention_days: int = 90, cache_path: str | Path | None = None) -> tuple[dict, dict, object]:
    """Get available UNG headlines and summarize strictly-before-cutoff windows.

    A 15-minute buffer avoids using news that may not yet have been available
    to a real-time scanner. Counts are date-stamped into the forecast snapshot.
    """
    key, secret, _ = _alpaca_credentials()
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=15)
    cache_file = Path(cache_path) if cache_path is not None else None
    cached = {}
    covered_from = now - timedelta(days=start_days)
    if cache_file is not None and cache_file.exists():
        try:
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            covered_from = datetime.fromisoformat(saved["covered_from"])
            cached = {str(item.get("id") or _article_key(item)): item for item in saved.get("articles", [])}
        except (OSError, ValueError, KeyError, TypeError):
            cached = {}
            covered_from = now - timedelta(days=start_days)
    latest_cached = max(
        (datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")) for item in cached.values()),
        default=None,
    )
    request_start = max(covered_from, latest_cached - timedelta(days=3)) if latest_cached else covered_from
    params = {"symbols": "UNG", "start": request_start.isoformat(),
              "end": cutoff.isoformat(), "sort": "desc", "limit": "50", "include_content": "false"}
    digest, pages = hashlib.sha256(), 0
    token = None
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
            raise DataValidationError(f"Alpaca news request failed: HTTP {exc.code}.") from exc
        digest.update(raw)
        payload = json.loads(raw)
        for article in payload.get("news", []):
            article_id = str(article.get("id") or _article_key(article))
            cached[article_id] = article
        token = payload.get("next_page_token")
        pages += 1
        if not token:
            break
        # A bounded initial backfill prevents a first scan from spending minutes
        # paging through years of news. Later scans fetch only a small overlap.
        if pages >= 6:
            truncated = True
            break
    retention_floor = now - timedelta(days=retention_days)
    articles = []
    for article in cached.values():
        try:
            created = datetime.fromisoformat(article["created_at"].replace("Z", "+00:00"))
            if created >= retention_floor:
                articles.append(article)
        except (KeyError, ValueError, TypeError):
            continue
    if truncated and articles:
        covered_from = min(datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")) for item in articles)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = {"covered_from": covered_from.isoformat(), "articles": articles}
        cache_file.write_text(json.dumps(cache_payload, separators=(",", ":")), encoding="utf-8")
    parsed = []
    for article in articles:
        try:
            stamp = datetime.fromisoformat(article["created_at"].replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            if stamp > cutoff:
                continue
        except (KeyError, ValueError, TypeError):
            continue
        text = f"{article.get('headline', '')} {article.get('summary', '')}".lower()
        tokens = set(__import__("re").findall(r"[a-z]+", text))
        score = (len(tokens & POSITIVE) - len(tokens & NEGATIVE)) / max(len(tokens & POSITIVE) + len(tokens & NEGATIVE), 1)
        parsed.append((stamp.astimezone(timezone.utc), score, any(term in text for term in ENERGY)))
    def summarize(asof):
        if asof < covered_from:
            return {"news_count_24h": None, "news_count_72h": None,
                    "news_sentiment_24h": None, "news_sentiment_72h": None,
                    "news_negative_share_72h": None, "news_energy_count_72h": None}
        recent24 = [item for item in parsed if asof - timedelta(hours=24) <= item[0] <= asof]
        recent72 = [item for item in parsed if asof - timedelta(hours=72) <= item[0] <= asof]
        sentiment = lambda rows: sum(row[1] for row in rows) / len(rows) if rows else None
        return {"news_count_24h": float(len(recent24)), "news_count_72h": float(len(recent72)),
                "news_sentiment_24h": sentiment(recent24), "news_sentiment_72h": sentiment(recent72),
                "news_negative_share_72h": (sum(row[1] < 0 for row in recent72) / len(recent72)) if recent72 else None,
                "news_energy_count_72h": float(sum(row[2] for row in recent72))}
    features = summarize(cutoff)
    # Use close-of-session cutoffs for prior model origins so the available
    # historical headline stream can contribute to walk-forward training rows.
    import pandas as pd
    ET = ZoneInfo("America/New_York")
    history = {}
    if sessions is not None:
        for session in sessions:
            day = pd.Timestamp(session).date()
            asof = datetime.combine(day, datetime.min.time().replace(hour=16), tzinfo=ET).astimezone(timezone.utc)
            history[pd.Timestamp(day)] = summarize(asof)
    metadata = {"retrieved_at": now.isoformat(), "available_through": cutoff.isoformat(),
                "content_sha256": digest.hexdigest(), "source_url": URL,
                "articles": len(parsed), "pages_fetched": pages, "history_covered_from": covered_from.isoformat(),
                "backfill_truncated": truncated, "sentiment_method": "transparent keyword lexicon v1"}
    return features, metadata, pd.DataFrame.from_dict(history, orient="index")


def _article_key(article):
    return hashlib.sha256(
        f"{article.get('created_at','')}|{article.get('headline','')}|{article.get('url','')}".encode("utf-8")
    ).hexdigest()
