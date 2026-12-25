"""Evaluate a verified all-equity TASE opening checkpoint (default 10:05).

All data and the authorized official session decision come from the caller.
There is deliberately no public-page scraper, order path or default network transport.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from math import isclose, isfinite
from typing import Iterable
from zoneinfo import ZoneInfo

IL = ZoneInfo("Asia/Jerusalem")
CHECK = time(10, 5)
MIN_TURNOVER_ILS = 250_000
MAX_TASE_QUOTE_AGE = timedelta(minutes=5)
INDICES = ("TA-125", "TA-SME60")
INDEX_PAGES = {
    "TA-125": "https://market.tase.co.il/en/market_data/index/137/components/securities_data",
    "TA-SME60": "https://market.tase.co.il/en/market_data/index/147/components/securities_data",
}


@dataclass(frozen=True)
class IndexMembers:
    index: str
    effective_session: date
    available_at: datetime
    security_ids: frozenset[str]


@dataclass(frozen=True)
class EquityRoster:
    """Authorized point-in-time *all listed equities* roster, not index members.

    official_count must be the independent count from the same official export.
    The caller is responsible for verifying the export and effective date.
    """
    effective_session: date
    available_at: datetime
    security_ids: frozenset[str]
    official_count: int
    all_equities_verified: bool = False


@dataclass(frozen=True)
class OpeningSnapshot:
    security_id: str
    symbol: str
    opening_price: float
    previous_close: float
    open_at: datetime
    captured_at: datetime
    turnover_ils: float
    historical_1005_median_turnover_ils: float
    historical_session_count: int
    historical_baseline_available_at: datetime
    confirmed_open: bool = True
    verified_price_basis: bool = False
    baseline_checkpoint: time = CHECK


@dataclass(frozen=True)
class OpeningWatch:
    security_id: str
    symbol: str
    indices: tuple[str, ...]
    gap_pct: float
    turnover_ils: float
    turnover_multiple: float
    event_time: datetime
    detection_time: datetime
    snapshot_time: datetime
    status: str = field(default="WATCH_ONLY", init=False)
    kind: str = field(default="TASE_OPENING_GAP", init=False)


@dataclass(frozen=True)
class OpeningScan:
    state: str
    expected: int
    evaluable: int
    rejected: dict[str, int]
    watches: tuple[OpeningWatch, ...]
    blocked: tuple[tuple[str, str, str], ...] = ()


def _aware(t):
    return isinstance(t, datetime) and t.tzinfo is not None and t.utcoffset() is not None


def _positive(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x) and x > 0


def scan_opening(
    *, now: datetime, verified_trading_session: date | None,
    snapshots: Iterable[OpeningSnapshot], roster: EquityRoster | None = None,
    memberships: Iterable[IndexMembers] = (), checkpoint_time: time = CHECK,
    min_gap_pct: float = 3.0, min_turnover_multiple: float = 2.0,
    min_history_sessions: int = 5, max_snapshot_age: timedelta = timedelta(seconds=90),
) -> OpeningScan:
    """Caller must confirm that date is a TASE session with an authorized schedule.

    Compare published opening price with the previous same-basis close and
    cumulative ILS turnover with prior sessions at the same 10:05 local time.
    The default 2x volume threshold is an explicit research setting, not evidence.
    An index-only list is never a complete full-exchange roster. The caller may
    schedule another opening checkpoint with a genuinely same-time baseline.
    """
    if not _aware(now):
        raise ValueError("timezone-aware detection time required")
    if (not _positive(min_gap_pct) or not _positive(min_turnover_multiple)
            or min_turnover_multiple <= 1 or not isinstance(min_history_sessions, int)
            or isinstance(min_history_sessions, bool) or min_history_sessions < 1
            or not isinstance(max_snapshot_age, timedelta) or max_snapshot_age <= timedelta(0)):
        raise ValueError("invalid research thresholds")

    if (not isinstance(checkpoint_time, time) or checkpoint_time.tzinfo is not None
            or checkpoint_time < CHECK or checkpoint_time.second or checkpoint_time.microsecond):
        raise ValueError("invalid local opening checkpoint")

    local = now.astimezone(IL)
    day = local.date()
    if verified_trading_session != day:
        return OpeningScan("session_not_verified", 0, 0, {}, ())
    if (local.hour, local.minute) != (checkpoint_time.hour, checkpoint_time.minute):
        return OpeningScan("outside_1005_window" if checkpoint_time == CHECK else "outside_checkpoint_window", 0, 0, {}, ())
    bell = local.replace(hour=9, minute=25, second=0, microsecond=0)
    checkpoint = local.replace(hour=checkpoint_time.hour, minute=checkpoint_time.minute, second=0, microsecond=0)

    # Index metadata is retained as an optional compatibility argument only;
    # membership never controls eligibility nor establishes coverage.
    if roster is None:
        return OpeningScan("full_equity_roster_required", 0, 0, {}, ())
    if (not isinstance(roster, EquityRoster) or roster.all_equities_verified is not True
            or roster.effective_session != day or not _aware(roster.available_at)
            or roster.available_at >= bell or type(roster.official_count) is not int
            or roster.official_count <= 0 or not isinstance(roster.security_ids, frozenset)
            or len(roster.security_ids) != roster.official_count
            or not all(isinstance(v, str) and v.strip() and v == v.strip()
                       for v in roster.security_ids)):
        return OpeningScan("invalid_full_equity_roster", 0, 0, {}, ())
    instruments = roster.security_ids
    incoming: dict[str, OpeningSnapshot] = {}
    duplicates = set()
    for row in snapshots:
        if row.security_id not in instruments:
            continue
        if row.security_id in incoming and incoming[row.security_id] != row:
            duplicates.add(row.security_id)
        incoming[row.security_id] = row

    rejects: Counter[str] = Counter()
    picks: list[OpeningWatch] = []
    evaluable = 0
    blocked = []
    for sid in sorted(instruments):
        row = incoming.get(sid)
        if sid in duplicates:
            rejects["conflicting_snapshot"] += 1
            blocked.append((sid, row.symbol if row else "", "conflicting_snapshot"))
        elif row is None:
            rejects["missing_snapshot"] += 1
            blocked.append((sid, row.symbol if row else "", "missing_snapshot"))
        elif (row.confirmed_open is not True or (_aware(row.open_at) and row.open_at > now)):
            rejects["not_open_at_detection"] += 1
            blocked.append((sid, row.symbol if row else "", "not_open_at_detection"))
        elif not (_aware(row.open_at) and _aware(row.captured_at)
                  and bell <= row.open_at <= row.captured_at <= now
                  and now - row.captured_at <= max_snapshot_age
                  and row.captured_at >= checkpoint):
            rejects["unverified_or_stale_snapshot"] += 1
            blocked.append((sid, row.symbol if row else "", "unverified_or_stale_snapshot"))
        elif row.verified_price_basis is not True or not all(_positive(x) for x in (row.opening_price, row.previous_close)):
            rejects["invalid_price_basis"] += 1
            blocked.append((sid, row.symbol if row else "", "invalid_price_basis"))
        elif (not isinstance(row.turnover_ils, (int, float)) or isinstance(row.turnover_ils, bool)
                or not isfinite(row.turnover_ils) or row.turnover_ils < 0):
            rejects["invalid_turnover"] += 1
            blocked.append((sid, row.symbol if row else "", "invalid_turnover"))
        elif row.turnover_ils < MIN_TURNOVER_ILS:
            rejects["low_turnover_ils"] += 1
            blocked.append((sid, row.symbol if row else "", "low_turnover_ils"))
            evaluable += 1
        elif (row.baseline_checkpoint != checkpoint_time
              or not isinstance(row.historical_session_count, int) or isinstance(row.historical_session_count, bool)
              or row.historical_session_count < min_history_sessions
              or not _aware(row.historical_baseline_available_at) or row.historical_baseline_available_at >= bell
              or not _positive(row.historical_1005_median_turnover_ils)):
            rejects["missing_comparable_turnover_baseline"] += 1
            blocked.append((sid, row.symbol if row else "", "missing_comparable_turnover_baseline"))
        else:
            evaluable += 1
            gap = (row.opening_price - row.previous_close) * 100 / row.previous_close
            multiple = row.turnover_ils / row.historical_1005_median_turnover_ils
            if gap < min_gap_pct or isclose(gap, min_gap_pct, rel_tol=0., abs_tol=1e-9):
                rejects["gap_not_above_threshold"] += 1
            elif multiple < min_turnover_multiple:
                rejects["turnover_not_unusual"] += 1
                blocked.append((sid, row.symbol if row else "", "turnover_not_unusual"))
            else:
                picks.append(OpeningWatch(sid, row.symbol, (),
                                          round(gap, 4), row.turnover_ils,
                                          round(multiple, 4), row.open_at.astimezone(timezone.utc),
                                          now.astimezone(timezone.utc), row.captured_at.astimezone(timezone.utc)))
    state = "evaluated" if evaluable == len(instruments) else "partial"
    return OpeningScan(state, len(instruments), evaluable, dict(rejects), tuple(picks), tuple(blocked))
