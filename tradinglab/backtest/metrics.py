"""Performance statistics + statistical evidence (bootstrap CI of expectancy) from engine results."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, pstdev, stdev
from typing import Dict, List, Optional

from ..core import calendar as cal
from ..core.bars import Series

MIN_TRADES_FOR_EVIDENCE = 30


def max_drawdown(values: List[float]):
    peak, mdd, mdd_pct = float("-inf"), 0.0, 0.0
    for v in values:
        peak = max(peak, v)
        dd = peak - v
        mdd = max(mdd, dd)
        if peak > 0:
            mdd_pct = max(mdd_pct, dd / peak)
    return mdd, mdd_pct


def bootstrap_ci(xs: List[float], iters: int = 2000, alpha: float = 0.10, seed: int = 1):
    """Percentile bootstrap CI of the mean. Deterministic (seeded)."""
    if len(xs) < 2:
        return None, None
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def evidence(rs: List[float]) -> dict:
    """Grade the evidence that a strategy's expectancy (in R) is positive."""
    n = len(rs)
    if n == 0:
        return dict(n=0, grade="no_data", grade_he="אין עסקאות", mean_r=None, ci_low=None, ci_high=None, t_stat=None)
    m = mean(rs)
    lo, hi = bootstrap_ci(rs) if n >= 2 else (None, None)
    t = (m / (stdev(rs) / sqrt(n))) if n >= 3 and stdev(rs) > 0 else None
    if n < MIN_TRADES_FOR_EVIDENCE:
        g, he = "insufficient", f"מדגם קטן ({n} עסקאות) — לא ניתן להסיק"
    elif lo is not None and lo > 0:
        g, he = "positive", "תוחלת חיובית מובהקת (90%) בבדיקה היסטורית"
    elif m > 0:
        g, he = "inconclusive", "תוחלת חיובית אך לא מובהקת — לא הוכח"
    else:
        g, he = "negative", "תוחלת שלילית או אפסית — לא להשתמש"
    return dict(n=n, grade=g, grade_he=he, mean_r=round(m, 4), ci_low=None if lo is None else round(lo, 4),
                ci_high=None if hi is None else round(hi, 4), t_stat=None if t is None else round(t, 2))


def _benchmark(bench: Optional[Series], start: str, end: str, fx) -> Optional[dict]:
    if not bench or not bench.bars or not start:
        return None
    from datetime import datetime
    s, e = datetime.fromisoformat(start), datetime.fromisoformat(end)
    bars = [b for b in bench.bars if s <= b.time <= e] or bench.bars
    b0, b1 = bars[0], bars[-1]
    usd = b1.close / b0.open - 1
    d0, d1 = cal.to_et(b0.time).date(), cal.to_et(b1.time).date()
    ils = (1 + usd) * fx.rate(d1) / fx.rate(d0) - 1
    return dict(symbol=bench.symbol, return_usd_pct=round(100 * usd, 2), return_ils_pct=round(100 * ils, 2),
                synthetic=bench.synthetic)


def _max_streak(flags) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def summarize(res: dict, benchmark: Optional[Series] = None, fx=None) -> dict:
    trades = res["trades"]
    start_ils = res["start_ils"]
    eq_daily = list(res["daily_equity"].values())
    pnls = [t["pnl_ils"] for t in trades]
    rs = [t["r_multiple"] for t in trades if t["r_multiple"] is not None]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gp, gl = sum(wins), -sum(losses)
    end_ils = eq_daily[-1] if eq_daily else start_ils
    mdd, mdd_pct = max_drawdown([start_ils] + eq_daily)
    rets = [(b / a - 1) for a, b in zip([start_ils] + eq_daily, eq_daily) if a > 0]
    sharpe = sortino = None
    if len(rets) >= 20 and pstdev(rets) > 0:
        sharpe = round(mean(rets) / pstdev(rets) * sqrt(252), 2)
        dn = [r for r in rets if r < 0]
        if len(dn) > 1 and pstdev(dn) > 0:
            sortino = round(mean(rets) / pstdev(dn) * sqrt(252), 2)
    days = len(eq_daily)
    years = days / 252 if days else 0
    cagr = ((end_ils / start_ils) ** (1 / years) - 1) if years >= 0.5 and end_ils > 0 else None

    by_strat = defaultdict(list)
    for t in trades:
        by_strat[t["strategy"]].append(t)
    strat_rows = {}
    for name, ts in sorted(by_strat.items()):
        r = [t["r_multiple"] for t in ts if t["r_multiple"] is not None]
        p = [t["pnl_ils"] for t in ts]
        strat_rows[name] = dict(trades=len(ts), net_pnl_ils=round(sum(p), 2),
                                win_rate_pct=round(100 * sum(1 for x in p if x > 0) / len(p), 1),
                                evidence=evidence(r))
    pf = res.get("portfolio") or {}
    fxs = fx
    return dict(
        synthetic=res.get("synthetic", False),
        sources=res.get("sources", []),
        mode=res.get("mode"),
        start=res.get("start"), end=res.get("end"), trading_days=days,
        trades=len(trades),
        start_ils=start_ils, end_ils=round(end_ils, 2),
        net_pnl_ils=round(end_ils - start_ils, 2),
        return_pct=round(100 * (end_ils / start_ils - 1), 2),
        cagr_pct=None if cagr is None else round(100 * cagr, 2),
        realized_pnl_ils=round(sum(pnls), 2),
        win_rate_pct=round(100 * len(wins) / len(trades), 1) if trades else None,
        profit_factor=round(gp / gl, 2) if gl > 0 else None,
        avg_win_ils=round(mean(wins), 2) if wins else None,
        avg_loss_ils=round(mean(losses), 2) if losses else None,
        max_drawdown_ils=round(mdd, 2), max_drawdown_pct=round(100 * mdd_pct, 2),
        sharpe=sharpe, sortino=sortino,
        fees_usd=pf.get("fees_usd"), fx_costs_usd=pf.get("fx_costs_usd"),
        avg_bars_held=round(mean(t["bars_held"] for t in trades), 1) if trades else None,
        max_consec_losses=_max_streak([p <= 0 for p in pnls]),
        payoff_ratio=round(mean(wins) / -mean(losses), 2) if wins and losses and mean(losses) < 0 else None,
        avg_mfe_pct=round(mean(t["mfe_pct"] for t in trades if t.get("mfe_pct") is not None), 2) if trades else None,
        avg_mae_pct=round(mean(t["mae_pct"] for t in trades if t.get("mae_pct") is not None), 2) if trades else None,
        exit_reasons=dict(Counter(t["reason"] for t in trades)),
        rejections=(res.get("risk") or {}).get("rejections", {}),
        halted=(res.get("risk") or {}).get("halted", False),
        evidence=evidence(rs),
        by_strategy=strat_rows,
        benchmark=_benchmark(benchmark, res.get("start"), res.get("end"), fxs) if fxs else None,
    )
