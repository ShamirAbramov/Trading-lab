"""Stable scanner entry point for TASE watch observations (not auto-scheduled)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import unicodedata

from .event_radar import watch_payload
from .radar_aggregator import timestamp
from .event_radar.tase_opening import IL
from .event_radar.maya import fetch_maya_events
from .event_radar.tase_opening import INDICES, scan_opening

# Requested path. Its wire schema, permission and headers have NOT been verified.
# No request is made by this module; transport must be supplied and authorized.
PROPOSED_MAYA_ENDPOINT = "https://mayaapi.tase.co.il/api/report/filter"
DEFAULT_UNIVERSE = Path(__file__).with_name("event_radar") / "tase_universe.json"
_SUFFIX = re.compile(r'(?:\s+|[,–-])\s*(?:בע\s*["\'״׳]?\s*מ|\(בע\s*["\'״׳]?\s*מ\))\s*[.]?$')


def normalize_company_name(value: object) -> str:
    """Conservative matching: normalize whitespace and terminal corporate suffix only."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value)
    value = " ".join(value.split()).strip()
    return _SUFFIX.sub("", value).strip(" ,–-")


@dataclass(frozen=True)
class Issuer:
    security_id: str
    yahoo_symbol: str | None
    maya_name: str | None
    aliases: tuple[str, ...]
    exchange_symbol: str | None = None


def load_universe(path: Path = DEFAULT_UNIVERSE) -> tuple[dict, tuple[Issuer, ...]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("issuers"), list):
        raise ValueError("invalid universe envelope")
    rows = []
    seen = set()
    for v in raw["issuers"]:
        sid, y, name = (v.get(k) for k in ("security_id", "yahoo_symbol", "maya_name"))
        aliases = v.get("aliases", [])
        exch = v.get("exchange_symbol")
        if (not isinstance(sid, str) or not sid.isascii() or not sid.isdigit() or sid in seen
            or (y is not None and (not isinstance(y, str) or not re.fullmatch(r"[0-9A-Z][0-9A-Z.\-]{0,25}\.TA", y)))
            or (exch is not None and (not isinstance(exch, str) or not re.fullmatch(r"[0-9A-Z][0-9A-Z.\-]{0,25}", exch)))
            or (not y and not exch) or (name is not None and not normalize_company_name(name))
            or not isinstance(aliases, list) or not all(normalize_company_name(alias) for alias in aliases)):
            raise ValueError("invalid or duplicate issuer mapping")
        rows.append(Issuer(sid, y, name, tuple(aliases), exch))
        seen.add(sid)
    # Historical composition completeness and provider identity coverage are distinct.
    if raw.get("membership_complete") is True:
        memberships, counts = raw.get("memberships", {}), raw.get("official_index_counts", {})
        if not raw.get("snapshot_as_of") or set(memberships) != set(INDICES) or set(counts) != set(INDICES):
            raise ValueError("complete membership must carry dated roster and official counts")
        for key in INDICES:
            members, expected = memberships[key], counts[key]
            if (not isinstance(expected, int) or isinstance(expected, bool) or expected <= 0
                or not isinstance(members, list) or len(set(members)) != len(members)
                or len(members) != expected or not set(members) <= seen):
                raise ValueError("incomplete index membership rows")
    return raw, tuple(rows)


def resolve_issuer(issuers: tuple[Issuer, ...], *, security_id=None, company_name=None) -> Issuer | None:
    """Prefer security identifier; never resolve an ambiguous or mismatched identity."""
    if security_id not in (None, ""):
        sid = str(security_id).lstrip("0")
        matches = [i for i in issuers if i.security_id.lstrip("0") == sid]
    else:
        target = normalize_company_name(company_name)
        if not target:
            return None
        matches = [i for i in issuers if target in {normalize_company_name(x) for x in (i.maya_name, *i.aliases)}]
    return matches[0] if len(matches) == 1 else None


def adapt_report_rows(payload: Mapping, *,
                      issuers: tuple[Issuer, ...],
                      field_map: Mapping[str, str],
                      envelope: str) -> tuple[dict, ...]:
    """Map a provider-specific envelope using a documented caller configuration.

    No field names from the proposed upstream API are assumed to be real.
    Title words do not infer category and no timestamp or URL is synthesized.
    """
    if not isinstance(payload, Mapping) or not isinstance(payload.get(envelope), list):
        raise ValueError("unknown provider response envelope")
    required = {"report_id", "title", "published_at", "category", "source_url"}
    if (not required <= set(field_map) or not {"security_id", "company_name"} & set(field_map)
            or not all(isinstance(v, str) and v for v in field_map.values())):
        raise ValueError("provider field mapping is incomplete")
    out = []
    for raw in payload[envelope]:
        if not isinstance(raw, Mapping):
            continue
        row = {canon: raw.get(field) for canon, field in field_map.items()}
        issuer = resolve_issuer(issuers, security_id=row.get("security_id"), company_name=row.get("company_name"))
        if issuer:
            row["symbol"] = issuer.yahoo_symbol or issuer.exchange_symbol
            out.append(row)
    return tuple(out)


def scan_maya_payload(fetch_json, *, detection_time: datetime, issuers: tuple[Issuer, ...],
                      field_map: Mapping[str, str], envelope: str, category_map=None):
    """Sandbox adapter: injected authorized JSON fetch; an error is not 'no reports'."""
    rows = lambda: adapt_report_rows(fetch_json(), issuers=issuers, field_map=field_map, envelope=envelope)
    return tuple(watch_payload(e) for e in fetch_maya_events(rows, detection_time=detection_time,
                                                            category_map=category_map))


def scan_tase_opening_payload(**kwargs):
    """Stable callable used by future ingestion; preserves incomplete-coverage counters."""
    result = scan_opening(**kwargs)
    return dict(state=result.state, expected=result.expected, evaluable=result.evaluable,
                rejected=result.rejected, blocked=result.blocked, detection_time=kwargs["now"].isoformat(),
                watches=[watch_payload(e) for e in result.watches])


def build_tase_snapshot(*, maya_watches, opening_payload, quotes_by_symbol, as_of: datetime,
                        issuers=(), quote_max_age=timedelta(minutes=5)):
    """Map both TASE scanners to the shared wire contract without inventing quotes."""
    now = timestamp(as_of)
    if now is None or quote_max_age <= timedelta(0):
        raise ValueError("timezone-aware as_of and positive quote_max_age required")
    by_id = {i.security_id: i for i in issuers}
    by_symbol = {(i.yahoo_symbol or i.exchange_symbol): i for i in issuers}
    opening = opening_payload or {}
    groups = {"active_watch": [], "blocked_watch": []}

    def append(*, ident, raw, trigger, reject=None, sid=None):
        sym = raw.get("symbol")
        issuer = by_id.get(sid) or by_symbol.get(sym)
        sym = sym or (issuer.yahoo_symbol or issuer.exchange_symbol if issuer else f"TASE:{sid}")
        quote = quotes_by_symbol.get(sym, {})
        bid, ask = quote.get("bid"), quote.get("ask")
        from math import isfinite
        valid_quotes = all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (bid, ask)) and ask >= bid
        qt = timestamp(quote.get("quote_time")) if valid_quotes else None
        if reject is None:
            if qt is None:
                reject = "MISSING_DATA"
            elif not now - quote_max_age <= qt <= now:
                reject = "STALE_DATA"
            elif quote.get("liquidity_passed") is not True:
                reject = quote.get("reject_reason") or "LIQUIDITY_NOT_VERIFIED"
        status = "WATCH_ONLY" if reject is None else "WATCH_ONLY_BLOCKED"
        item = dict(alert_id=ident, market="TASE", symbol=sym, status=status,
                    company_name=(issuer.maya_name or next(iter(issuer.aliases), None)) if issuer else None,
                    trigger_type=trigger, headline=raw.get("title"),
                    source_url=raw.get("source_url"), event_time=raw.get("event_time"),
                    quote_time=qt.isoformat() if qt else None, detection_time=raw.get("detection_time"),
                    is_simulated_fill=False,
                    metrics=dict(last_price=quote.get("price"), currency="ILS",
                                 gap_from_open_pct=quote.get("gap_from_open_pct"),
                                 change_from_prev_close_pct=quote.get("change_from_prev_close_pct"),
                                 opening_gap_from_prev_close_pct=raw.get("gap_pct"),
                                 dollar_or_ils_volume=raw.get("turnover_ils", quote.get("turnover_ils")),
                                 spread_pct=100 * (ask - bid) / ((ask + bid) / 2) if valid_quotes else None),
                    eligibility=dict(liquidity_passed=reject is None, reject_reason=reject, is_simulated_fill=False))
        groups["active_watch" if reject is None else "blocked_watch"].append(item)

    for row in maya_watches:
        published = timestamp(row.get("event_time"))
        if published is None or not now - timedelta(hours=24) <= published <= now:
            continue
        append(ident=f"MAYA:{row['event_id']}:{row['symbol']}", raw=row, trigger="MAYA_REPORT")
    if opening.get("detection_time"):
        day = timestamp(opening["detection_time"]).astimezone(IL).date()
        for row in opening.get("watches", []):
            append(ident=f"TASE-OPEN:{day}:{row['security_id']}", raw=row, trigger="TASE_OPENING_GAP",
                   sid=row["security_id"])
        for sid, sym, why in opening.get("blocked", []):
            codes = {"turnover_not_unusual": "LOW_ILS_VOLUME", "unverified_or_stale_snapshot": "STALE_DATA",
                     "not_open_at_detection": "NOT_OPEN_AT_DETECTION"}
            append(ident=f"TASE-OPEN:{day}:{sid}", raw={"symbol": sym, "detection_time": opening["detection_time"]},
                   trigger="TASE_OPENING_CHECK", reject=codes.get(why, "MISSING_DATA"), sid=sid)
    rejects = opening.get("rejected", {})
    coverage = dict(source_status="verified" if opening.get("state") == "evaluated" else "partial",
                    universe_size=opening.get("expected"), scanned_ok=opening.get("evaluable"),
                    stale_data=rejects.get("unverified_or_stale_snapshot", 0) if opening else None,
                    missing_data=sum(rejects.get(k, 0) for k in (
                       "conflicting_snapshot", "missing_snapshot", "invalid_price_basis",
                       "missing_comparable_turnover_baseline", "invalid_turnover")) if opening else None)
    return {"as_of": now.isoformat(), "coverage": coverage, **groups}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local TASE Event Radar universe; no network calls.")
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    args = parser.parse_args()
    meta, rows = load_universe(args.universe)
    print(json.dumps(dict(mode="WATCH_ONLY", complete=meta.get("complete") is True,
                          issuer_rows=len(rows), snapshot_as_of=meta.get("snapshot_as_of"),
                          membership_complete=meta.get("membership_complete") is True,
                          official_index_counts=meta.get("official_index_counts"),
                          mode_has_no_live_ingestion=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
