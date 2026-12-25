"""Fixture-testable US WATCH_ONLY intake, without credentials or network I/O.

Provider shape references:
  https://docs.alpaca.markets/us/reference/news-3
  https://finnhub.io/docs/api/company-news
  https://www.sec.gov/edgar/searchedgar/rss-feeds

Callers supply their authorized provider functions and a quote snapshot.
Dollar volume must be an explicitly calculated USD input on the caller's
documented window, never share volume or an invented value.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
import re
from urllib.parse import urlsplit
from hashlib import sha256
from xml.etree import ElementTree

_SYMBOL = re.compile(r"[A-Z][A-Z0-9.\-]{0,14}")
_MAX_SEC_XML = 2_000_000
_CIK = re.compile(r"/archives/edgar/data/([0-9]+)/", re.IGNORECASE)
_WATCH_FIELDS = ("active_watch", "blocked_watch")
_MIN_DOLLAR_VOLUME = Decimal("500000")
_MAX_SPREAD_PCT = Decimal("0.5")
US_QUOTE_MAX_AGE = timedelta(minutes=5)


@dataclass(frozen=True)
class USNews:
    source: str
    event_id: str
    symbol: str
    title: str
    event_time: datetime
    detection_time: datetime
    event_time_basis: str
    source_url: str | None


def _timestamp(value: object, *, epoch_seconds: bool = False, rfc822: bool = False) -> datetime | None:
    try:
        if epoch_seconds:
            if type(value) is not int:
                return None
            value = datetime.fromtimestamp(value, tz=timezone.utc)
        elif isinstance(value, str):
            if rfc822:
                value = parsedate_to_datetime(value)
            else:
                value = datetime.fromisoformat(value)
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _url(value: object, *, sec: bool = False) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 2000:
        return None
    if any(ord(c) <= 32 for c in value) or "\\" in value:
        return None
    try:
        p = urlsplit(value)
        if (p.scheme == "https" and p.hostname and p.username is None and p.password is None and
                p.port in (None, 443) and (not sec or p.hostname in {"www.sec.gov", "sec.gov"})):
            return value
    except ValueError:
        pass
    return None


def _symbols(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        # Finnhub company news uses a single related ticker; commas are
        # accepted only as an explicit list of literal tickers.
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return ()
    candidates = (s.strip().upper() for s in value if isinstance(s, str))
    return tuple(dict.fromkeys(s for s in candidates if _SYMBOL.fullmatch(s)))


def _ident(value: object) -> str | None:
    if type(value) is int:
        value = str(value)
    return value if isinstance(value, str) and 0 < len(value) <= 200 and value.isprintable() else None


def _sec_rows(payload: object, sec_symbols: Callable[[str], Iterable[str]]) -> Iterable[tuple]:
    if not isinstance(payload, (bytes, str)) or len(payload) > _MAX_SEC_XML:
        raise ValueError("expected bounded SEC RSS or Atom document")
    xml = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    if len(xml) > _MAX_SEC_XML or b"\0" in xml or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", xml, re.IGNORECASE):
        raise ValueError("DTD/entity declarations or unsupported encoding in SEC feed")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise ValueError("invalid SEC feed XML") from exc
    for entry in root.iter():
        kind = entry.tag.rsplit("}", 1)[-1]
        if kind not in {"entry", "item"}:
            continue
        children = {x.tag.rsplit("}", 1)[-1]: x for x in entry}
        def value(key):
            elem = children.get(key)
            return elem.text.strip() if elem is not None and elem.text else None
        link = children.get("link")
        url = _url((link.get("href") or link.text) if link is not None else None, sec=True)
        if not url:
            continue
        # A CIK is not an exchange ticker. Use only the caller's explicit lookup.
        m = _CIK.search(urlsplit(url).path)
        if not m:
            continue
        mapped = sec_symbols(m.group(1).lstrip("0") or "0")
        symbols = mapped if isinstance(mapped, str) else tuple(mapped or ())
        if kind == "entry":
            clock = "published" if "published" in children else "updated"
            published = _timestamp(value(clock))
        else:
            clock = "pubDate"
            published = _timestamp(value(clock), rfc822=True)
        yield value("id") or value("guid") or url, symbols, value("title"), published, clock, url


def normalize_news(
    source: str,
    payload: object,
    *,
    detection_time: datetime,
    sec_symbols: Callable[[str], Iterable[str]] | None = None,
) -> tuple[USNews, ...]:
    """Normalize Alpaca, Finnhub or SEC feed rows; skip ambiguous timestamps.

    The SEC Atom 'updated' field, when used, describes a filing notice update,
    not the time of the underlying corporate event. The basis stays explicit.
    """
    seen = _timestamp(detection_time) if isinstance(detection_time, datetime) else None
    if seen is None:
        raise ValueError("detection_time must be timezone-aware")
    source = source.upper()
    if source == "SEC":
        if sec_symbols is None:
            raise ValueError("an explicit SEC CIK-to-symbol resolver is required")
        rows = _sec_rows(payload, sec_symbols)
    elif source in ("ALPACA", "FINNHUB"):
        if source == "ALPACA" and isinstance(payload, Mapping):
            payload = payload.get("news")
        if not isinstance(payload, (list, tuple)):
            raise ValueError("expected provider news list")
        if source == "ALPACA":
            rows = ((r.get("id"), r.get("symbols"), r.get("headline"), _timestamp(r.get("created_at")),
                     "created_at", _url(r.get("url"))) for r in payload if isinstance(r, Mapping)
                    and (r.get("updated_at") is None or
                         ((_timestamp(r.get("updated_at")) is not None) and _timestamp(r.get("updated_at")) <= seen)))
        else:
            rows = ((r.get("id"), r.get("related"), r.get("headline"),
                     _timestamp(r.get("datetime"), epoch_seconds=True),
                     "datetime", _url(r.get("url"))) for r in payload if isinstance(r, Mapping))
    else:
        raise ValueError("unsupported US news source")
    found = {}
    for identifier, symbols, title, published, basis, url in rows:
        identifier = _ident(identifier)
        if not identifier or published is None or published > seen or not isinstance(title, str) or not title.strip():
            continue
        for ticker in _symbols(symbols):
            key = (f"{source}:{identifier}", ticker)
            found.setdefault(key, USNews(source, key[0], ticker, title.strip()[:1000], published, seen, basis, url))
    return tuple(sorted(found.values(), key=lambda item: (item.event_time, item.event_id, item.symbol)))


def fetch_news(source: str, fetch_payload: Callable[[], object], *, detection_time: datetime,
               sec_symbols: Callable[[str], Iterable[str]] | None = None) -> tuple[USNews, ...]:
    """Call an injected authorized provider; propagate errors instead of masking outages."""
    if not isinstance(detection_time, datetime) or _timestamp(detection_time) is None:
        raise ValueError("detection_time must be timezone-aware")
    return normalize_news(source, fetch_payload(), detection_time=detection_time, sec_symbols=sec_symbols)


US_TRADING = False


def _decimal(value: object) -> Decimal | None:
    if type(value) not in {str, int, float, Decimal}:
        return None
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        return None
    return d if d.is_finite() and abs(d) < Decimal("1e20") else None


def _eligibility(quote: Mapping[str, object], now: datetime, max_age: timedelta) -> tuple:
    quote_time = _timestamp(quote.get("quote_time"))
    bid, ask, price, volume = (_decimal(quote.get(x)) for x in ("bid", "ask", "price", "dollar_volume"))
    both = bid is not None and ask is not None and bid > 0 and ask >= bid
    spread = 100 * (ask - bid) / ((ask + bid) / 2) if both else None
    if not both and price is not None and 0 < price < 1 and (volume is None or volume <= _MIN_DOLLAR_VOLUME):
        reason = "PRICE_BELOW_1_USD"
    elif not both and (bid is None or ask is None) and price is not None and 0 < price < 2:
        reason = "PRICE_BELOW_2_NO_QUOTE"
    elif not both or quote_time is None or volume is None or volume < 0 or price is None or price <= 0:
        reason = "MISSING_DATA"
    elif quote_time > now or now - quote_time > max_age:
        reason = "STALE_DATA"
    elif volume <= _MIN_DOLLAR_VOLUME:
        reason = "LOW_DOLLAR_VOLUME"
    elif spread >= _MAX_SPREAD_PCT:
        reason = "WIDE_SPREAD"
    else:
        reason = None
    return reason, quote_time, spread, volume


def build_us_snapshot(
    news: Iterable[USNews], quotes_by_symbol: Mapping[str, Mapping[str, object]], *,
    as_of: datetime, coverage: Mapping[str, object] | None = None, quote_max_age: timedelta = US_QUOTE_MAX_AGE,
) -> dict:
    """Evaluate snapshots with strict USD volume/spread gates; never execute a fill."""
    now = _timestamp(as_of) if isinstance(as_of, datetime) else None
    if now is None or not isinstance(quote_max_age, timedelta) or quote_max_age <= timedelta(0):
        raise ValueError("need timezone-aware as_of and positive quote_max_age")
    groups = {key: [] for key in _WATCH_FIELDS}
    visible = [(e, _timestamp(e.detection_time), _timestamp(e.event_time)) for e in news]
    visible = [(e, detected, published) for e, detected, published in visible
               if detected is not None and published is not None and now - timedelta(hours=24) <= published <= detected <= now]
    for event, detected, published in sorted(visible, key=lambda v: (v[1], v[0].event_id, v[0].symbol)):
        quote = quotes_by_symbol.get(event.symbol, {})
        quote = quote if isinstance(quote, Mapping) else {}
        reason, quote_time, spread, volume = _eligibility(quote, now, quote_max_age)
        status = "WATCH_ONLY" if reason is None else "WATCH_ONLY_BLOCKED"
        price = _decimal(quote.get("price"))
        change = _decimal(quote.get("change_from_prev_close_pct"))
        gap = _decimal(quote.get("gap_from_open_pct"))
        row = {
            "alert_id": f"US:{event.source}:{event.symbol}:{sha256(event.event_id.encode()).hexdigest()[:24]}",
            "status": status, "is_simulated_fill": False,
            "headline": event.title, "trigger_type": {"ALPACA": "ALPACA_NEWS", "FINNHUB": "FINNHUB_NEWS",
                                                   "SEC": "SEC_FILING"}[event.source],
            "metrics": {"last_price": float(price) if price is not None else None,
                        "dollar_or_ils_volume": float(volume) if volume is not None else None,
                        "spread_pct": float(spread) if spread is not None else None,
                        "change_from_prev_close_pct": float(change) if change is not None else None,
                        "gap_from_open_pct": float(gap) if gap is not None else None, "currency": "USD"},
            "event_id": event.event_id, "symbol": event.symbol, "title": event.title, "source": event.source,
            "source_url": event.source_url, "market": "US",
            "event_time": published.isoformat(), "detection_time": detected.isoformat(),
            "eligibility_time": now.isoformat(),
            "event_time_basis": event.event_time_basis,
            "quote_time": quote_time.isoformat() if quote_time else None,
            "disposition": "WATCH_ONLY" if reason is None else "WATCH_ONLY_BLOCKED",
            "eligibility": {"liquidity_passed": reason is None, "reject_reason": reason, "is_simulated_fill": False,
                            "spread_pct": float(spread) if spread is not None else None,
                            "dollar_volume": float(volume) if volume is not None else None},
        }
        groups["active_watch" if reason is None else "blocked_watch"].append(row)
    return {"as_of": now.isoformat(), "trading_enabled": US_TRADING, "coverage": dict(coverage or {}), **groups}
