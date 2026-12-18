"""NYSE trading calendar, US/Eastern time zone (no tzdata needed), T+N settlement.

Holiday rules follow NYSE Rule 7.2. Special one-off closures are listed explicitly.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone, tzinfo
from functools import lru_cache
from typing import Optional, Tuple

ZERO, HOUR = timedelta(0), timedelta(hours=1)


def _nth_weekday(y: int, m: int, weekday: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, m: int, weekday: int) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


class _USEastern(tzinfo):
    """America/New_York with post-2007 DST rules, implemented without tzdata."""

    def _dst_bounds(self, y):
        start = datetime.combine(_nth_weekday(y, 3, 6, 2), time(2))   # 2nd Sunday March 02:00
        end = datetime.combine(_nth_weekday(y, 11, 6, 1), time(1))    # 1st Sunday Nov 01:00 std (=02:00 DST)
        return start, end

    def dst(self, dt):
        if dt is None:
            return ZERO
        start, end = self._dst_bounds(dt.year)
        local = dt.replace(tzinfo=None)
        if end <= local < end + HOUR:
            return ZERO if dt.fold else HOUR
        if start <= local < start + HOUR:
            return HOUR if dt.fold else ZERO
        return HOUR if start <= local < end else ZERO

    def utcoffset(self, dt):
        return timedelta(hours=-5) + self.dst(dt)

    def tzname(self, dt):
        return "EDT" if self.dst(dt) else "EST"

    def fromutc(self, dt):
        y = dt.year
        start, end = self._dst_bounds(y)
        naive = dt.replace(tzinfo=None)
        # DST in UTC: from 07:00 UTC on start day to 06:00 UTC on end day
        if start + timedelta(hours=5) <= naive < end + timedelta(hours=5):
            return (naive - timedelta(hours=4)).replace(tzinfo=self, fold=0)
        standard = naive - timedelta(hours=5)
        return standard.replace(tzinfo=self, fold=int(end <= standard < end + HOUR))

    def __repr__(self):
        return "US/Eastern"

    def __reduce__(self):
        return (_get_et, ())


_ET = _USEastern()


def _get_et():
    return _ET


ET = _ET
UTC = timezone.utc

SPECIAL_CLOSURES = {
    date(2007, 1, 2),                         # President Ford
    date(2012, 10, 29), date(2012, 10, 30),  # Hurricane Sandy
    date(2018, 12, 5),                        # President G.H.W. Bush
    date(2025, 1, 9),                         # President Carter
}


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(y, month, day)


def _observed(d: date, saturday_to_friday: bool = True) -> Optional[date]:
    if d.weekday() == 5:
        return d - timedelta(days=1) if saturday_to_friday else None
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def holidays(y: int) -> frozenset:
    h = set()
    ny = _observed(date(y, 1, 1), saturday_to_friday=False)
    if ny:
        h.add(ny)
    h.add(_nth_weekday(y, 1, 0, 3))          # MLK
    h.add(_nth_weekday(y, 2, 0, 3))          # Washington's Birthday
    h.add(_easter(y) - timedelta(days=2))    # Good Friday
    h.add(_last_weekday(y, 5, 0))            # Memorial Day
    if y >= 2022:
        h.add(_observed(date(y, 6, 19)))     # Juneteenth
    h.add(_observed(date(y, 7, 4)))          # Independence Day
    h.add(_nth_weekday(y, 9, 0, 1))          # Labor Day
    h.add(_nth_weekday(y, 11, 3, 4))         # Thanksgiving
    h.add(_observed(date(y, 12, 25)))        # Christmas
    # New Year falling on Saturday of NEXT year is not observed on Dec 31 (NYSE rule)
    h |= {d for d in SPECIAL_CLOSURES if d.year == y}
    return frozenset(h)


@lru_cache(maxsize=64)
def early_closes(y: int) -> frozenset:
    e = set()
    e.add(_nth_weekday(y, 11, 3, 4) + timedelta(days=1))   # day after Thanksgiving
    jul3 = date(y, 7, 3)
    if jul3.weekday() < 4:                                 # Mon-Thu, July 4 is a weekday
        e.add(jul3)
    dec24 = date(y, 12, 24)
    if dec24.weekday() < 4:                                # Mon-Thu
        e.add(dec24)
    return frozenset(d for d in e if d not in holidays(y))


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


def next_trading_day(d: date, n: int = 1) -> date:
    step = 1 if n >= 0 else -1
    k = abs(n)
    while k:
        d += timedelta(days=step)
        if is_trading_day(d):
            k -= 1
    return d


def prev_trading_day(d: date) -> date:
    return next_trading_day(d, -1)


def settlement_date(trade_day: date, t_plus: int = 1) -> date:
    """US equities settle T+1 since 2024-05-28 (T+2 before)."""
    if trade_day < date(2024, 5, 28) and t_plus == 1:
        t_plus = 2
    return next_trading_day(trade_day, t_plus) if t_plus else trade_day


def session(d: date) -> Optional[Tuple[datetime, datetime]]:
    """(open, close) as aware ET datetimes, or None when closed."""
    if not is_trading_day(d):
        return None
    close = time(13, 0) if d in early_closes(d.year) else time(16, 0)
    return datetime.combine(d, time(9, 30), ET), datetime.combine(d, close, ET)


def to_et(dt: datetime) -> datetime:
    if dt.utcoffset() is None:
        raise ValueError("naive datetime")
    return dt.astimezone(ET)


def trading_days(start: date, end: date):
    d = start
    while d <= end:
        if is_trading_day(d):
            yield d
        d += timedelta(days=1)
