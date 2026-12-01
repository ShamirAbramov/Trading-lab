"""Strategy interface. One instance per symbol. Strategies see each bar once, at its CLOSE,
and can only use data up to and including that bar. Orders fill at the NEXT bar's open."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, Optional


@dataclass(frozen=True)
class Buy:
    stop_price: Optional[float] = None
    stop_dist: Optional[float] = None      # price units below fill
    stop_pct: Optional[float] = None
    target_r: Optional[float] = 2.0        # None/0 = no fixed target
    target_price: Optional[float] = None   # absolute target (wins over target_r)
    trail_dist: Optional[float] = None     # trailing stop distance (price units), updated at closes
    time_stop: Optional[int] = None        # exit at next open after N bars held
    score: float = 0.5                     # setup strength 0..1 (used to rank simultaneous signals)
    tag: str = ""


@dataclass(frozen=True)
class Sell:
    tag: str = ""


@dataclass
class SessionInfo:
    day: date
    open: float
    prev_close: Optional[float]
    minutes_from_open: float
    minutes_to_close: float
    high: float
    low: float
    vwap: float
    cum_volume: float
    bar_index: int
    rvol: Optional[float]                  # cumulative volume vs. same time-of-day on prior days


@dataclass
class Context:
    symbol: str
    bar: object
    et: datetime
    session: SessionInfo
    in_position: bool
    entry_price: Optional[float] = None
    bars_held: int = 0


class Strategy:
    name = "base"
    kind = "swing"            # "day" or "swing"
    title_he = ""
    params: Dict[str, object] = {}

    def __init__(self, **kw):
        unknown = set(kw) - set(self.params)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; allowed {sorted(self.params)}")
        self.p = {**self.params, **kw}
        self.setup()

    def setup(self):
        pass

    def on_bar(self, ctx: Context):
        raise NotImplementedError

    def describe(self) -> str:
        changed = {k: v for k, v in self.p.items() if self.params.get(k) != v}
        return self.name + (("(" + ", ".join(f"{k}={v}" for k, v in changed.items()) + ")") if changed else "")
