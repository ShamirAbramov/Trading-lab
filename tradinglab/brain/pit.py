"""Point-in-time data access (pre-merge check R1 / item 9): a provider that cannot see past a moment.

Wraps any data provider. daily() keeps only bars of days BEFORE the as_of day (a day's bar is complete only after its
close); intraday() keeps only bars that had CLOSED by as_of (bar open time + interval <= as_of). Everything else is
passed through. Used for every model the AI desk consults on a signal, so a model cannot read bars from after the
signal, live or in a replay."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone


def _minutes(interval: str) -> int:
    s = str(interval).lower()
    if s.endswith("m"):
        return int(s[:-1] or 1)
    if s.endswith("h"):
        return 60 * int(s[:-1] or 1)
    if s.endswith("d"):
        return 1440 * int(s[:-1] or 1)
    return 5


def _t(x) -> datetime:
    if isinstance(x, datetime):
        return x if x.tzinfo else x.replace(tzinfo=timezone.utc)
    d = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


class PointInTime:
    def __init__(self, provider, as_of):
        self._p = provider
        self.as_of = _t(as_of)

    def daily(self, symbol, *a, **kw):
        s = self._p.daily(symbol, *a, **kw)
        day = self.as_of.date()
        return replace(s, bars=[b for b in s.bars if b.time.astimezone(timezone.utc).date() < day])

    def intraday(self, symbol, interval="5m", *a, **kw):
        s = self._p.intraday(symbol, interval, *a, **kw)
        step = timedelta(minutes=_minutes(interval))
        return replace(s, bars=[b for b in s.bars if b.time + step <= self.as_of])

    def __getattr__(self, name):
        return getattr(self._p, name)
