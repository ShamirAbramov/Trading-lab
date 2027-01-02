"""Opt-in active-exit research policy, deterministic decisions, no execution [DOT]."""
from __future__ import annotations

from dataclasses import dataclass, replace, asdict
from datetime import datetime, timedelta
from decimal import Decimal as D
from typing import Optional, Mapping, Any

from .alpaca_executor import dec, utc, plain, floor_step, ceil_step

ACTIVE_POLICY = "ACTIVE_R_SCALE_TRAIL"
BASELINE_POLICY = "FIXED_2R"


@dataclass(frozen=True)
class Position:
    direction: str
    entry_price: D
    initial_stop: D
    initial_qty: D
    qty_increment: D
    min_qty: D
    price_increment: D
    fill_time: datetime
    stop: D
    watermark: D
    scale_requested: bool = False
    scaled_qty: D = D(0)
    scale_reconciled: bool = False
    breakeven_armed: bool = False
    last_bar_end: Optional[datetime] = None
    revision: int = 0

    @property
    def risk(self):
        return abs(self.entry_price - self.initial_stop)

    @property
    def remaining(self):
        return self.initial_qty - self.scaled_qty

    @property
    def long(self):
        return self.direction == "LONG"

    def to_dict(self):
        return {k:plain(v) if isinstance(v,D) else v.isoformat() if isinstance(v,datetime) else v
                for k,v in asdict(self).items()}

    @classmethod
    def from_dict(cls, value: Mapping):
        data=dict(value)
        for k in ("entry_price","initial_stop","initial_qty","qty_increment","min_qty","price_increment","stop","watermark","scaled_qty"):
            data[k]=dec(data[k],k,positive=k!="scaled_qty")
        for k in ("fill_time","last_bar_end"):
            if data.get(k) is not None:
                data[k]=utc(datetime.fromisoformat(data[k]),k)
        return cls(**data)


@dataclass(frozen=True)
class PositionBar:
    end: datetime
    open: D
    high: D
    low: D
    close: D
    prior_atr: D
    session_close: Optional[datetime] = None
    closed: bool = True


@dataclass(frozen=True)
class PositionDecision:
    action: str
    quantity: D
    price_level: Optional[D]
    position: Position


class PositionManager:
    """Pure policy. Inputs must be final/closed. A decision is never a fill."""

    @staticmethod
    def start(direction, entry_price, initial_stop, qty, qty_increment, min_qty, price_increment, fill_time):
        e,s,q,step,minimum,tick=(dec(v,k) for v,k in zip(
            (entry_price,initial_stop,qty,qty_increment,min_qty,price_increment),
            ("entry","stop","qty","qty_increment","min_qty","tick")))
        direction=direction.upper()
        if direction not in {"LONG","SHORT"} or (direction=="LONG" and s>=e) or (direction=="SHORT" and s<=e):
            raise ValueError("invalid fill-relative initial stop")
        if q<minimum or q%step:
            raise ValueError("filled quantity not representable")
        return Position(direction,e,s,q,step,minimum,tick,utc(fill_time,"fill_time"),s,e)

    @staticmethod
    def _tighten(p: Position, candidate: D):
        # Round away from the old stop (no optimistic finer tick).
        level=(floor_step(candidate,p.price_increment) if p.long else ceil_step(candidate,p.price_increment))
        if level<=0:
            return p.stop
        return max(p.stop,level) if p.long else min(p.stop,level)

    @staticmethod
    def confirm_scale(p: Position,cumulative_scale_qty: Any) -> Position:
        q=dec(cumulative_scale_qty,"cumulative scale fill",positive=False)
        expected=floor_step(p.initial_qty/2,p.qty_increment)
        if not p.scale_requested or q<p.scaled_qty or q>expected or q%p.qty_increment:
            raise ValueError("inconsistent reconciled scale fill")
        if p.scale_reconciled:
            if q!=p.scaled_qty:
                raise ValueError("terminal scale reconciliation contradicted")
            return p
        # A zero or partial terminal exit is not silently retried.
        return replace(p,scaled_qty=q,scale_reconciled=True,revision=p.revision+1)

    @classmethod
    def evaluate(cls,p: Position,bar: PositionBar) -> PositionDecision:
        t=utc(bar.end,"closed bar")
        if bar.closed is not True:
            raise ValueError("forming bar")
        if t<=p.fill_time or (p.last_bar_end is not None and t<=p.last_bar_end):
            return PositionDecision("HOLD",D(0),None,p)
        o,h,l,c,a=(dec(v,k) for v,k in zip((bar.open,bar.high,bar.low,bar.close,bar.prior_atr),
                                            ("open","high","low","close","prior ATR")))
        if l>min(o,c) or h<max(o,c) or h<l:
            raise ValueError("invalid OHLC")
        updated=replace(p,last_bar_end=t,revision=p.revision+1)
        # Prior stop alone is active throughout this bar. New stop/trail uses
        # closed data and becomes effective on the following bar only.
        if (p.long and l<=p.stop) or (not p.long and h>=p.stop):
            return PositionDecision("STOP",p.remaining,min(o,p.stop) if p.long else max(o,p.stop),updated)
        if bar.session_close is not None:
            close=utc(bar.session_close,"session_close")
            if t>=close-timedelta(minutes=5):
                return PositionDecision("EOD",p.remaining,c,updated)
        direction=D(1) if p.long else D(-1)
        raw_hard=p.entry_price+direction*D("3.5")*p.risk
        hard=ceil_step(raw_hard,p.price_increment) if p.long else floor_step(raw_hard,p.price_increment)
        favorable=h if p.long else l
        attained=direction*(favorable-p.entry_price)/p.risk
        if p.scale_reconciled and ((p.long and h>=hard) or (not p.long and l<=hard)):
            # Conservative target price: no favorable opening gap bonus.
            return PositionDecision("HARD_TARGET",p.remaining,hard,updated)
        updated=replace(updated,watermark=max(p.watermark,h) if p.long else min(p.watermark,l))
        if attained>=1 and not p.breakeven_armed:
            updated=replace(updated,stop=cls._tighten(updated,p.entry_price+direction*D(".05")*p.risk),
                            breakeven_armed=True)
        if p.scale_reconciled and p.scaled_qty>0:
            updated=replace(updated,stop=cls._tighten(updated,updated.watermark-direction*D("1.5")*a))
        if attained>=D("1.5") and not p.scale_requested:
            q=floor_step(p.initial_qty/2,p.qty_increment)
            updated=replace(updated,scale_requested=True)
            if q>=p.min_qty and p.initial_qty-q>=p.min_qty:
                level=p.entry_price+direction*D("1.5")*p.risk
                return PositionDecision("SCALE_OUT",q,ceil_step(level,p.price_increment) if p.long
                                        else floor_step(level,p.price_increment),updated)
            # An indivisible position cannot scale without rounding up risk.
            # Mark the omission, and allow a hard target only on a later bar.
            updated=replace(updated,scale_reconciled=True)
        return PositionDecision("HOLD",D(0),None,updated)
