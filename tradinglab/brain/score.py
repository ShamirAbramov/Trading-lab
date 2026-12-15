"""Opportunity quality score 0-100 with its full breakdown (owner, section 8).

NOT a probability of success. A higher score means more of the things we look for are present and checked.

Factors (each 0..1) and the starting weights. The weights are PROVISIONAL until the research lab tests them
(stage 5-6): every score carries weights_tested=False until then, and the app must say so.
  data_quality   ok 1, warn .5, unknown/too_early .3, block 0
  reward_risk    target distance / stop distance, 2R or more = 1
  cost           cost share of the planned risk (smaller is better)
  momentum       relative volume and % move vs a normal day, when known
  similar        average result of similar past cases (only with 10+ cases)
  proven_agents  the net stance of the agents that proved value (0.5 when none did)
  liquidity      known turnover / RVOL proxy
Missing factors are left out and the rest re-weighted, and the breakdown says which ones were missing.
"""
from __future__ import annotations

from typing import Dict, Optional

WEIGHTS = dict(data_quality=0.15, reward_risk=0.2, cost=0.1, momentum=0.15, similar=0.15, proven_agents=0.15,
               liquidity=0.1)
WEIGHTS_TESTED = False
COST_PCT = {"tase": 0.35, "us": 0.25}


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def factors(x: dict) -> Dict[str, Optional[float]]:
    st = x.get("setup") or {}
    f: Dict[str, Optional[float]] = {}
    f["data_quality"] = {"ok": 1.0, "warn": 0.5, "block": 0.0}.get(x.get("data_quality"), 0.3)
    p, s, t = st.get("price"), st.get("stop"), st.get("target")
    if p and s and t and p != s:
        f["reward_risk"] = _clip(abs(t - p) / abs(p - s) / 2.0)
    else:
        f["reward_risk"] = None
    if p and s and p != s:
        risk_pct = abs(p - s) / p * 100
        f["cost"] = _clip(1 - COST_PCT.get(x.get("market"), 0.25) / risk_pct / 0.5)   # cost = half the risk -> 0
    else:
        f["cost"] = None
    rv, ch = st.get("rvol"), st.get("change_pct")
    if rv is not None or ch is not None:
        parts = []
        if rv is not None:
            parts.append(_clip((float(rv) - 1) / 3))          # RVOL 4+ = 1
        if ch is not None:
            parts.append(_clip(abs(float(ch)) / 6))            # 6%+ move = 1
        f["momentum"] = sum(parts) / len(parts)
    else:
        f["momentum"] = None
    sim = x.get("similar") or {}
    f["similar"] = _clip(0.5 + float(sim["avg_pct"]) / 2) if sim.get("n", 0) >= 10 and sim.get("avg_pct") is not None else None
    w = x.get("weights") or {}
    num = den = 0.0
    for name, rep in (x.get("reports") or {}).items():
        ww = (w.get(name) or {}).get("weight", 0.0)
        if ww and rep.get("stance") in ("bull", "bear"):
            num += ww * (1 if rep["stance"] == "bull" else -1)
            den += ww
    f["proven_agents"] = _clip(0.5 + 0.5 * num / den) if den else None
    f["liquidity"] = _clip(float(st["turnover_usd"]) / 5e7) if st.get("turnover_usd") else (
        _clip(float(rv) / 2) if rv is not None else None)
    return f


def score(x: dict) -> dict:
    f = factors(x)
    have = {k: v for k, v in f.items() if v is not None}
    tot = sum(WEIGHTS[k] for k in have)
    val = round(100 * sum(WEIGHTS[k] * v for k, v in have.items()) / tot) if tot else None
    parts = [dict(factor=k, value=round(v, 3) if v is not None else None, weight=WEIGHTS[k],
                  points=round(100 * WEIGHTS[k] * v / tot, 1) if v is not None and tot else None) for k, v in f.items()]
    return dict(score=val, parts=parts, missing=[k for k, v in f.items() if v is None], weights_tested=WEIGHTS_TESTED,
                note_he="ציון איכות, לא סיכוי הצלחה. המשקלים זמניים עד שייבדקו במעבדת המחקר.")
