"""Causal publication-time tracking diagnostic for intraday signal records.

Closed legacy rows and cash-ledger P&L must not be rewritten. A timestamp alone is not
proof of execution: require a known observation timestamp, the first subsequent complete
5-minute session bar, no pre-entry crossed levels and uninterrupted bars until exit.
This module is research-only until reviewed and explicitly promoted.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite

from .core import calendar as cal


def _utc(s):
    try:
        t = datetime.fromisoformat(s)
        return t.astimezone(timezone.utc) if t.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def causal_path(rec, bars, now=None):
    """Return (eligible contiguous post-observation bars, issue).
    A missing first slot or later gap is unresolved, never replaced by an assumed fill.
    """
    st, seen = _utc(rec.get("signal_time")), _utc(rec.get("seen"))
    if st is None or seen is None:
        return [], "missing_observation_time"
    sess = cal.session(cal.to_et(st).date())
    if not sess:
        return [], "no_regular_session"
    op, cl = [t.astimezone(timezone.utc) for t in sess]
    gate = max(st, seen)
    step = timedelta(minutes=5)
    first = op if gate < op else op + ((gate-op)//step+1)*step
    if first >= cl:
        return [], "observation_after_last_entry"
    native = {}
    for b in bars:
        t = b.time.astimezone(timezone.utc) if b.time.tzinfo else None
        if t is not None and first <= t < cl and (t-op) % step == timedelta(0):
            if t in native:
                return [], "duplicate_bar"
            native[t] = b
    if not native:
        return [], "awaiting_bar"
    if now is not None:
        if now.tzinfo is None:
            return [], "invalid_observation_clock"
        asof = now.astimezone(timezone.utc)
        native = {t:b for t,b in native.items() if t + step <= asof}
        if not native:
            return [], "awaiting_completed_bar"
    last = max(native)
    path = []
    t = first
    while t <= last:
        if t not in native:
            return path, "missing_bar"
        b = native[t]
        o,h,l,c = b.open,b.high,b.low,b.close
        if not all(isfinite(x) and x>0 for x in (o,h,l,c)) or not l<=min(o,c)<=max(o,c)<=h:
            return path, "invalid_bar"
        path.append(b)
        t += step
    return path, None


def publication_audit(recs):
    """Derived from immutable record snapshots, not a fill or profitability certification."""
    result = dict(closed=0, entry_before_seen=0, exit_before_seen=0,
                  missing_clock=0, eligible_model_closed=0, eligible_net_pct=None,
                  legacy_or_unverified=0)
    returns=[]
    for r in recs:
        if r.get("status")!="closed":
            continue
        result["closed"] += 1
        e,s,x=(_utc(r.get(k)) for k in ("entry_time","seen","exit_time"))
        if e is None or s is None:
            result["missing_clock"]+=1
        if e is not None and s is not None and e<s:
            result["entry_before_seen"]+=1
        if x is not None and s is not None and x<s:
            result["exit_before_seen"]+=1
        ret=r.get("ret_final")
        if (r.get("entry_basis")=="post_seen_5m_open_v2" and e is not None and s is not None
                and e>s and x is not None and x>e and not r.get("publication_issue")
                and isinstance(ret,(int,float)) and isfinite(ret)):
            result["eligible_model_closed"]+=1
            returns.append(ret)
        else:
            result["legacy_or_unverified"]+=1
    if returns:
        result["eligible_net_pct"]=sum(returns)/len(returns)
    return result
