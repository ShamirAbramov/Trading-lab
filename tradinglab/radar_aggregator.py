"""Versioned, observation-only public schema and deterministic 24-hour merge."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from math import isfinite
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from .event_radar.tase_opening import MIN_TURNOVER_ILS, MAX_TASE_QUOTE_AGE
from .us_event_radar import US_QUOTE_MAX_AGE

IL = ZoneInfo("Asia/Jerusalem")
UTC = timezone.utc
SCHEMA_VERSION = "1.0.0"
ACTIVE = "WATCH_ONLY"
BLOCKED = "WATCH_ONLY_BLOCKED"
LABELS = {ACTIVE: "מעקב בלבד (ללא כניסה)", BLOCKED: "נחסם בסינון נזילות, מרווח או נתונים"}
NONNEGATIVE_METRICS = ("last_price", "dollar_or_ils_volume", "spread_pct")
SIGNED_METRICS = ("change_from_prev_close_pct", "gap_from_open_pct", "opening_gap_from_prev_close_pct")
COVERAGE_COUNTS = {
    "TASE": ("universe_size", "scanned_ok", "stale_data", "missing_data"),
    "US": ("news_checked", "sec_filings_checked"),
}


def timestamp(value):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        return None
    return value.astimezone(UTC)


def _iso(t, tz=UTC):
    if t is None:
        return None
    return t.astimezone(tz).isoformat().replace("+00:00", "Z") if tz is UTC else t.astimezone(tz).isoformat()


def _string(x, length=200):
    return x.strip()[:length] if isinstance(x, str) and x.strip() else None


def _url(v):
    v = _string(v, 4000)
    if not v or any(c.isspace() or ord(c) < 32 for c in v) or "\\" in v:
        return None
    try:
        u = urlsplit(v)
        return (urlunsplit((u.scheme, u.netloc, u.path, "", ""))
                if u.scheme == "https" and u.hostname and not u.username and not u.password else None)
    except ValueError:
        return None


def _number(x, positive=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        if not isfinite(x):
            return None
    except (OverflowError, TypeError):
        return None
    return x if not positive or x >= 0 else None


def _mapping(x):
    return x if isinstance(x, Mapping) else {}


def _record(raw, gen, expected_market=None):
    if not isinstance(raw, Mapping):
        return None
    market = raw.get("market")
    aid, symbol = _string(raw.get("alert_id"), 128), _string(raw.get("symbol"), 40)
    observed = timestamp(raw.get("detection_time"))
    if (market not in ("TASE", "US") or (expected_market and expected_market != market)
            or not aid or not symbol or observed is None or not gen-timedelta(hours=24) <= observed <= gen):
        return None
    event, quote = timestamp(raw.get("event_time")), timestamp(raw.get("quote_time"))
    evaluated = timestamp(raw.get("eligibility_time"))
    if evaluated is None or not observed <= evaluated <= gen:
        evaluated = observed
    if event and event > observed:
        event = None
    if quote and quote > gen:
        quote = None
    eli = _mapping(raw.get("eligibility"))
    reasons = _string(eli.get("reject_reason"), 100)
    expected = ACTIVE if eli.get("liquidity_passed") is True else BLOCKED
    if (raw.get("status") not in (ACTIVE, BLOCKED)
            or raw.get("status") == BLOCKED and eli.get("liquidity_passed") is True
            or any(raw.get(k, False) is not False for k in ("is_simulated_fill", "trading_enabled"))
            or eli.get("is_simulated_fill", False) is not False):
        reasons = "INVALID_SAFETY_STATE"
    elif reasons:
        reasons = reasons.upper()
    elif market == "TASE" and symbol == "UNMAPPED.TA":
        reasons = "UNKNOWN_SYMBOL_MAPPING"
    elif event is None or quote is None:
        reasons = "MISSING_DATA"
    elif expected == BLOCKED:
        reasons = "UNSPECIFIED_FILTER"
    raw_metrics = _mapping(raw.get("metrics"))
    m = {x: _number(raw_metrics.get(x), positive=True) for x in NONNEGATIVE_METRICS}
    m.update({x: _number(raw_metrics.get(x)) for x in SIGNED_METRICS})
    m["currency"] = "ILS" if market == "TASE" else "USD"
    # This independent, public boundary cannot promote any US observation that fails its snapshot gate.
    if market == "US" and not reasons:
        if quote and (quote > evaluated or gen - quote > US_QUOTE_MAX_AGE):
            reasons = "STALE_DATA"
        elif m["spread_pct"] is None or m["dollar_or_ils_volume"] is None or not m["last_price"]:
            reasons = "MISSING_DATA"
        elif m["spread_pct"] >= .5:
            reasons = "WIDE_SPREAD"
        elif m["dollar_or_ils_volume"] <= 500_000:
            reasons = "LOW_DOLLAR_VOLUME"
    # Independent TASE validation so an improperly constructed batch cannot
    # promote unmapped or thin shares. Retained old watches become stale rather
    # than being advertised as current executable opportunities.
    if market == "TASE" and not reasons:
        if symbol == "UNMAPPED.TA":
            reasons = "UNKNOWN_SYMBOL_MAPPING"
        elif m["dollar_or_ils_volume"] is None or not m["last_price"]:
            reasons = "MISSING_DATA"
        elif quote and (quote < gen - MAX_TASE_QUOTE_AGE or quote.astimezone(IL).date() != gen.astimezone(IL).date()):
            reasons = "STALE_DATA"
        elif m["dollar_or_ils_volume"] < MIN_TURNOVER_ILS:
            reasons = "LOW_TURNOVER_ILS"
    status = BLOCKED if reasons else ACTIVE
    return dict(alert_id=aid, status=status, status_label_he=LABELS[status], market=market, symbol=symbol,
                event_time_basis=_string(raw.get("event_time_basis"), 50), security_id=_string(raw.get("security_id"), 20), company_name=_string(raw.get("company_name")), trigger_type=_string(raw.get("trigger_type"), 80),
                headline=_string(raw.get("headline"), 500), event_time=_iso(event), quote_time=_iso(quote),
                detection_time=_iso(observed), eligibility_time=_iso(evaluated), metrics=m, is_simulated_fill=False,
                eligibility=dict(liquidity_passed=not reasons, reject_reason=reasons, is_simulated_fill=False),
                source_url=_url(raw.get("source_url")))


def _count(d, k):
    v=d.get(k)
    return v if type(v) is int and v >= 0 else None


def _rows(env):
    if not isinstance(env, Mapping):
        return ()
    return [x for k in ("active_watch", "blocked_watch")
            for x in (env.get(k) if isinstance(env.get(k), (list, tuple)) else ())]


def aggregate(*, now: datetime, tase=None, us=None, previous=None) -> dict:
    """Deterministic merge of validated provider batches, retaining 24 hours.

    Rows missing identity / detection cannot be retained safely; count them
    explicitly. A genuine older watch can remain for context when the source
    is missing, but does not turn a new coverage snapshot green.
    """
    gen = timestamp(now)
    if gen is None:
        raise ValueError("timezone-aware generation time required")
    merged: dict[str, dict] = {}
    rejected_input = 0
    conflicts = set()
    coverage = {}
    prev = previous if (isinstance(previous, Mapping) and previous.get("schema_version") == SCHEMA_VERSION
                         and previous.get("trading_enabled") is False) else None
    batches = [(prev, None), (tase, "TASE"), (us, "US")]
    for batch, market in batches:
        for row in _rows(batch):
            item = _record(row, gen, market)
            if item is None:
                rejected_input += 1
                continue
            aid = item["alert_id"]
            prior = merged.get(aid)
            if prior and item["market"] != prior["market"]:
                conflicts.add(aid)
                continue
            if (prior is None or timestamp(item["eligibility_time"]) > timestamp(prior["eligibility_time"])
                    or (timestamp(item["eligibility_time"]) == timestamp(prior["eligibility_time"])
                        and (timestamp(item["detection_time"]) > timestamp(prior["detection_time"])
                             or (timestamp(item["detection_time"]) == timestamp(prior["detection_time"])
                                 and item["status"] == BLOCKED)))):
                merged[aid] = item
        if market:
            b = _mapping(batch)
            src = _mapping(b.get("coverage"))
            claimed = src.get("source_status")
            state = (claimed if claimed in ("verified", "partial", "unavailable", "not_configured")
                     else "unavailable" if batch is None else "partial")
            cover = {k: _count(src, k) for k in COVERAGE_COUNTS[market]}
            if state == "verified" and any(v is None for v in cover.values()):
                state = "partial"
            cover["source_status"] = state
            coverage[market.lower()] = cover
    for aid in conflicts:
        row = merged[aid]
        row.update(status=BLOCKED, status_label_he=LABELS[BLOCKED],
                   eligibility=dict(liquidity_passed=False, reject_reason="ALERT_ID_CONFLICT", is_simulated_fill=False))

    ordered = sorted(merged.values(), key=lambda x: (timestamp(x["detection_time"]), x["alert_id"]), reverse=True)
    active = [x for x in ordered if x["status"] == ACTIVE]
    blocked = [x for x in ordered if x["status"] == BLOCKED]
    for m, c in coverage.items():
        c.update(active_watch_count=sum(x["market"].lower() == m for x in active),
                 blocked_watch_count=sum(x["market"].lower() == m for x in blocked))
    return dict(schema_version=SCHEMA_VERSION, generated_at_utc=_iso(gen), generated_at_ist=_iso(gen, IL),
                trading_enabled=False, coverage_summary=coverage, rejected_input_count=rejected_input,
                active_watch=active, blocked_watch=blocked)


def write_batch(home, *, market, batch, distribution_approved=False):
    """Store a producer batch atomically, private unless explicitly cleared for Pages."""
    import json
    import os
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    if market not in COVERAGE_COUNTS or type(distribution_approved) is not bool:
        raise ValueError("require TASE or US and explicit distribution approval")
    if not isinstance(batch, Mapping) or any(not isinstance(batch.get(k), (list, tuple)) for k in
                                             ("active_watch", "blocked_watch")):
        raise ValueError("invalid event radar batch")
    base = Path(home) / "market"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"event_radar_{market.lower()}.json"
    contents = dict(batch, visibility="public_approved" if distribution_approved else "private")
    temp = None
    try:
        with NamedTemporaryFile(dir=base, prefix=".event-radar-", mode="w",
                                encoding="utf-8", delete=False) as output:
            temp = Path(output.name)
            json.dump(contents, output, ensure_ascii=False, allow_nan=False)
            output.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path
