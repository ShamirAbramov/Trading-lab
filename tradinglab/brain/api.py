"""Stable entry points for other workstreams (strategy lab, missed-move review, new virtual accounts).

Use these instead of writing journal records by hand; the record format may grow, these signatures will not.
All of them are record-only and point-in-time safe (an outcome must be known after its event).

  record_decision(home, key, t_event, market, symbol, strategy, action, features=None, side="long",
                  reasons_he=None, account=None, version=None)            -> bool (added)
  record_outcome(home, key, t_event, t_known, ret_pct, exit_reason=None, pnl_ils=None, cost_pct=None,
                 mfe_pct=None, mae_pct=None, market=None, symbol=None)     -> bool
  record_missed(home, key, t_event, t_known, market, symbol, move_pct, why_missed_he, features=None) -> bool
  add_hypothesis(home, text_he, source)                                    -> bool (False if already there)
  register_experiment(...) / run_experiment(...)                          = lab.register / lab.run
  similar_cases(home, features, as_of, strategy=None, market=None, k=10)   = memory.similar
  level(home, agent) / update_levels(home)                                 = levels.level / levels.update
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import VERSION, lab, levels, memory


def record_decision(home: str, key: str, t_event: str, market: str, symbol: str, strategy: str, action: str,
                    features: Optional[Dict[str, float]] = None, side: str = "long",
                    reasons_he: Optional[List[str]] = None, account: Optional[str] = None,
                    version: Optional[str] = None) -> bool:
    kind = "reject" if action in ("skip", "reject", "wait") else "trade" if action == "enter" else "decision"
    return memory.append(home, [dict(kind=kind, key=key, t_event=t_event, market=market, symbol=symbol, side=side,
                                     strategy=strategy, features=features or {},
                                     decision=dict(action=action, reason_he="; ".join(reasons_he or []), account=account),
                                     versions=dict(brain=VERSION, strategy=version))]) == 1


def record_outcome(home: str, key: str, t_event: str, t_known: str, ret_pct: float, exit_reason: Optional[str] = None,
                   pnl_ils: Optional[float] = None, cost_pct: Optional[float] = None, mfe_pct: Optional[float] = None,
                   mae_pct: Optional[float] = None, market: Optional[str] = None, symbol: Optional[str] = None) -> bool:
    res = dict(ret_pct=float(ret_pct), exit_reason=exit_reason, pnl_ils=pnl_ils, cost_pct=cost_pct, mfe_pct=mfe_pct,
               mae_pct=mae_pct, net_of_cost=True)
    return memory.append(home, [dict(kind="outcome", key=key, t_event=t_event, t_known=t_known, market=market,
                                     symbol=symbol, result={k: v for k, v in res.items() if v is not None})]) == 1


def record_missed(home: str, key: str, t_event: str, t_known: str, market: str, symbol: str, move_pct: float,
                  why_missed_he: str, features: Optional[Dict[str, float]] = None) -> bool:
    """A move the system did not take. t_event = when it started; t_known = when it was seen as a big move."""
    return memory.append(home, [dict(kind="missed", key=key, t_event=t_event, t_known=t_known, market=market,
                                     symbol=symbol, features=features or {},
                                     decision=dict(action="missed", move_pct=move_pct, why=why_missed_he))]) == 1


def add_hypothesis(home: str, text_he: str, source: str, key: Optional[str] = None) -> bool:
    """A research hypothesis (item 28). key: stable id (default: from the text); same key = same hypothesis."""
    import hashlib
    k = key or (source + ":" + hashlib.sha256(text_he.encode()).hexdigest()[:10])
    return lab.add_hypotheses(home, [dict(key=k, text_he=text_he, source=source)]) == 1


register_experiment = lab.register
run_experiment = lab.run
similar_cases = memory.similar
level = levels.level
update_levels = levels.update
