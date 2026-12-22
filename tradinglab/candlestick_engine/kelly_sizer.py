"""Point-in-time fractional Kelly research comparison [DOT].

Pure sizing helper, no brokerage integration or paper-risk override. Events
must be complete round-trip, net-of-cost realised R outcomes, not individual
legs, marked positions, target hits, or future scheduled exits.
"""
from dataclasses import dataclass
from datetime import datetime,timezone
from decimal import Decimal as D,InvalidOperation
from typing import Optional,Iterable

VARIANT="ROLLING_QUARTER_KELLY_RESEARCH"
WINDOW=30
MIN_SAMPLES=20
DEFAULT_RISK=D(".0075")
MIN_RISK=D(".004")
MAX_RISK=D(".011")

@dataclass(frozen=True)
class ClosedTradeR:
    trade_id:str
    closed_at:datetime
    sequence:int
    net_r:D

@dataclass(frozen=True)
class KellySizing:
    risk_fraction:D
    status:str
    reason:str
    samples:int
    win_rate:Optional[D]=None
    avg_win_r:Optional[D]=None
    avg_loss_r:Optional[D]=None
    expectancy_r:Optional[D]=None
    payoff_ratio:Optional[D]=None
    quarter_kelly:Optional[D]=None
    variant:str=VARIANT

def _utc(t):
    if not isinstance(t,datetime) or t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("timezone-aware event time required")
    return t.astimezone(timezone.utc)

def _r(x):
    if x is None or isinstance(x,bool):raise ValueError("missing R")
    try:r=D(str(x))
    except (ValueError,InvalidOperation):raise ValueError("invalid R")
    if not r.is_finite():raise ValueError("nonfinite R")
    return r

def kelly_size(events:Iterable[ClosedTradeR],*,decision_time:datetime,
               decision_sequence:Optional[int]=None)->KellySizing:
    """Last 30 strictly eligible closes; at timestamp ties require lower sequence.

    Outcomes after the cutoff are never inspected. Entire event metadata is
    required to be chronological; duplicate eligible trade IDs fail closed.
    Warmup uses the fixed .75% prior, but once the sample reaches 20, a
    nonpositive expectancy/Kelly or undefined loss denominator abstains. This
    intentionally does not promote zero/negative Kelly to the .4% floor.
    """
    at=_utc(decision_time)
    if decision_sequence is not None and (type(decision_sequence) is not int or decision_sequence<0):
        raise ValueError("invalid decision sequence")
    prior=None
    eligible=[]
    ids=set()
    for e in events:
        stamp=_utc(e.closed_at)
        if type(e.sequence) is not int or e.sequence<0:
            raise ValueError("invalid close event sequence")
        order=(stamp,e.sequence)
        if prior is not None and order<=prior:
            raise ValueError("trade close events must be strictly chronological")
        prior=order
        visible=stamp<at or (stamp==at and decision_sequence is not None and e.sequence<decision_sequence)
        if visible:
            if not isinstance(e.trade_id,str) or not e.trade_id or e.trade_id in ids:
                raise ValueError("invalid or duplicate eligible closed trade ID")
            ids.add(e.trade_id)
            eligible.append(e)
    recent=eligible[-WINDOW:]
    n=len(recent)
    try:rs=[_r(e.net_r) for e in recent]
    except ValueError:return KellySizing(D(0),"ABSTAIN","MISSING_OR_INVALID_R",n)
    if n<MIN_SAMPLES:
        return KellySizing(DEFAULT_RISK,"WARMUP_DEFAULT","FEWER_THAN_20_ELIGIBLE_CLOSED_TRADES",n)
    wins=[r for r in rs if r>0]
    losses=[-r for r in rs if r<0]
    W=D(len(wins))/D(n)
    expectancy=sum(rs,D(0))/D(n)
    win_avg=sum(wins,D(0))/D(len(wins)) if wins else None
    loss_avg=sum(losses,D(0))/D(len(losses)) if losses else None
    stats=dict(win_rate=W,avg_win_r=win_avg,avg_loss_r=loss_avg,expectancy_r=expectancy)
    if expectancy<=0:
        return KellySizing(D(0),"ABSTAIN","NONPOSITIVE_NET_EXPECTANCY",n,**stats)
    if win_avg is None or loss_avg is None or loss_avg<=0:
        return KellySizing(D(0),"ABSTAIN","DEGENERATE_WIN_LOSS_PAYOFF",n,**stats)
    payoff=max(win_avg/loss_avg,D(".5"))
    quarter=(W-(D(1)-W)/payoff)*D(".25")
    stats.update(payoff_ratio=payoff,quarter_kelly=quarter)
    if quarter<=0:
        return KellySizing(D(0),"ABSTAIN","NONPOSITIVE_KELLY",n,**stats)
    return KellySizing(max(MIN_RISK,min(MAX_RISK,quarter)),"SIZED","POSITIVE_QUARTER_KELLY",n,**stats)
