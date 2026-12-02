"""Opportunity ranking driven by MEASURED out-of-sample performance (evidence file).

score = 100 * (0.55*E + 0.25*S + 0.20*L) * N
  E evidence of the strategy (0 unless >=30 OOS trades; full weight only if the 90% CI of
    expectancy is above zero), S setup strength from the strategy, L liquidity, N news multiplier.
An opportunity from a strategy without positive evidence is always labeled "לא הוכח".
"""
from __future__ import annotations

from math import log10
from typing import Optional

from .backtest.metrics import MIN_TRADES_FOR_EVIDENCE

GRADE_HE = {"positive": "חיובי מובהק בבדיקה היסטורית — לא מבטיח עתיד", "inconclusive": "לא הוכח — תוצאה לא מובהקת",
            "negative": "שלילי בבדיקות — לא מומלץ", "insufficient": "לא הוכח — מעט מדי עסקאות",
            "no_data": "אין בדיקה היסטורית", None: "אין בדיקה היסטורית"}
NEWS_MULT = {"high": 0.3, "medium": 0.75, "low": 1.0, "unknown": 0.9, None: 0.9}


def evidence_factor(ev: Optional[dict], synthetic: bool = False) -> float:
    if not ev or synthetic or ev.get("n", 0) < MIN_TRADES_FOR_EVIDENCE or ev.get("mean_r") is None:
        return 0.0
    m = ev["mean_r"]
    lo = ev["ci_low_adj"] if "ci_low_adj" in ev else ev.get("ci_low")   # family-wise bound when available
    if m <= 0:
        return 0.0
    base = max(0.0, min(1.0, 0.4 + m * 2))
    return base if (lo is not None and lo > 0) else base * 0.4


def liquidity_factor(adv: Optional[float]) -> float:
    if not adv or adv <= 0:
        return 0.3
    return max(0.0, min(1.0, (log10(adv) - 6) / 3))   # $1M -> 0, $1B -> 1


def score_opportunity(strategy: str, setup_score: float, adv: Optional[float], news_level: Optional[str],
                      evidence_db: Optional[dict], symbol: Optional[str] = None) -> dict:
    sdb = (evidence_db or {}).get("strategies", {}).get(strategy)
    synthetic = bool((evidence_db or {}).get("synthetic"))
    ev = sdb["evidence"] if sdb else None
    E = evidence_factor(ev, synthetic)
    S = max(0.0, min(1.0, setup_score))
    L = liquidity_factor(adv)
    N = NEWS_MULT.get(news_level, 0.9)
    score = round(100 * (0.55 * E + 0.25 * S + 0.20 * L) * N, 1)
    grade = ev["grade"] if ev else "no_data"
    label = GRADE_HE.get(grade, grade)
    if synthetic:
        label = "הראיות חושבו על נתונים סינתטיים — לא תקף"
    sym_ev = (sdb or {}).get("by_symbol", {}).get(symbol or "", None)
    return dict(score=score, evidence_grade=grade if not synthetic else "synthetic", evidence_label=label,
                proven=E > 0 and grade == "positive" and not synthetic,
                evidence_n=ev["n"] if ev else 0, evidence_mean_r=ev["mean_r"] if ev else None,
                evidence_ci_low=ev["ci_low"] if ev else None, symbol_history=sym_ev,
                components=dict(evidence=round(E, 3), setup=round(S, 3), liquidity=round(L, 3), news=N))


def strategy_priority(evidence_db: Optional[dict]):
    """priority_fn for the engine: rank simultaneous signals by proven evidence."""
    def fn(symbol: str, strategy: str) -> float:
        sdb = (evidence_db or {}).get("strategies", {}).get(strategy)
        return evidence_factor(sdb["evidence"] if sdb else None, bool((evidence_db or {}).get("synthetic")))
    return fn
