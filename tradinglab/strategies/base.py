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
    breakeven_r: Optional[float] = None    # move the stop up to the entry price once a close reaches +N R
    trail_ref: str = "close"               # trailing stop anchor: "close" (last close) or "high" (chandelier)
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
    exit_params: Dict[str, object] = {}   # optional exit overrides shared by a family; defaults = no change

    def __init__(self, **kw):
        allowed = {**self.exit_params, **self.params}
        unknown = set(kw) - set(allowed)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; allowed {sorted(allowed)}")
        self.p = {**allowed, **kw}
        self.setup()

    def setup(self):
        pass

    def on_bar(self, ctx: Context):
        raise NotImplementedError

    def describe(self) -> str:
        defaults = {**self.exit_params, **self.params}
        changed = {k: v for k, v in self.p.items() if defaults.get(k) != v}
        return self.name + (("(" + ", ".join(f"{k}={v}" for k, v in changed.items()) + ")") if changed else "")


# Exit overrides (research knobs). None = keep the strategy's own exit; 0 = remove that exit.
SWING_EXIT_PARAMS: Dict[str, object] = dict(x_stop_atr=None, x_target_r=None, x_trail_atr=None, x_trail_ref=None,
                                            x_be_r=None, x_time_stop=None)
DAY_EXIT_PARAMS: Dict[str, object] = dict(SWING_EXIT_PARAMS, x_skip_open_min=0, x_last_entry_min=None,
                                          x_vwap_exit=False)


def apply_exit_overrides(buy: Buy, p: Dict[str, object], atr: Optional[float]) -> Buy:
    """Rewrite a Buy's exit geometry from x_* params (only those that are set). Uses data known at the signal bar."""
    from dataclasses import replace
    ch = {}
    if p.get("x_stop_atr") and atr:
        ch.update(stop_dist=p["x_stop_atr"] * atr, stop_price=None, stop_pct=None)
    if p.get("x_target_r") is not None:
        ch.update(target_r=p["x_target_r"] or None, target_price=None)
    if p.get("x_trail_atr") is not None and (atr or not p["x_trail_atr"]):
        ch.update(trail_dist=(p["x_trail_atr"] * atr) if p["x_trail_atr"] else None)
    if p.get("x_trail_ref"):
        ch.update(trail_ref=p["x_trail_ref"])
    if p.get("x_be_r") is not None:
        ch.update(breakeven_r=p["x_be_r"] or None)
    if p.get("x_time_stop") is not None:
        ch.update(time_stop=p["x_time_stop"] or None)
    return replace(buy, **ch) if ch else buy
