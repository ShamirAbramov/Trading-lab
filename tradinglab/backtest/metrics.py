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
# A "positive" grade also needs enough INDEPENDENT clusters (weeks when entry times are given). With ~10 weeks
# the bootstrap tail used for the multiple-testing bound is a handful of resampled weeks, too coarse to trust.
MIN_CLUSTERS_FOR_POSITIVE = 20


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


def cluster_bootstrap(groups: List[List[float]], iters: int = 4000, seed: int = 1):
    """Block bootstrap of the mean: resample whole clusters (e.g. all trades entered in one week).
    Trades taken in the same week across many symbols move together with the market, so treating
    them as independent makes the confidence interval far too narrow. Returns the sorted resampled
    means (ratio estimator: sum of R / number of trades in the resample)."""
    k = len(groups)
    sums = [sum(g) for g in groups]
    cnts = [len(g) for g in groups]
    rng = random.Random(seed)
    out = []
    for _ in range(iters):
        s = c = 0.0
        for _ in range(k):
            j = rng.randrange(k)
            s += sums[j]
            c += cnts[j]
        out.append(s / c if c else 0.0)
    out.sort()
    return out


def _week(t) -> tuple:
    if isinstance(t, str):
        from datetime import datetime as _dt
        t = _dt.fromisoformat(t)
    return tuple(cal.to_et(t).date().isocalendar()[:2]) if getattr(t, "tzinfo", None) else tuple(t.isocalendar()[:2])


def evidence(rs: List[float], times: Optional[List] = None, n_tests: int = 1, alpha: float = 0.10) -> dict:
    """Grade the evidence that a strategy's expectancy (in R) is positive.

    rs      R-multiples of the out-of-sample trades.
    times   optional entry times (same order as rs). When given, the CI is a BLOCK bootstrap over
            calendar weeks (trades of the same week are correlated), not an i.i.d. bootstrap.
    n_tests how many strategies were tested in the same family (e.g. 12 swing strategies). The
            'positive' grade needs the lower bound of a Bonferroni-adjusted one-sided interval
            (alpha/2/n_tests) above zero, so testing many strategies does not manufacture winners.
    ci_low/ci_high stay the plain 90% interval (for display); ci_low_adj is the family-wise bound."""
    n = len(rs)
    n_tests = max(1, int(n_tests or 1))
    if n == 0:
        return dict(n=0, grade="no_data", grade_he="אין עסקאות", mean_r=None, ci_low=None, ci_high=None, t_stat=None,
                    ci_low_adj=None, n_tests=n_tests, n_clusters=0, p_boot=None, method="none")
    m = mean(rs)
    t = (m / (stdev(rs) / sqrt(n))) if n >= 3 and stdev(rs) > 0 else None
    lo = hi = lo_adj = p = None
    n_cl, method = n, "iid"
    if n >= 2:
        if times is not None and len(times) == n:
            by: Dict[tuple, List[float]] = defaultdict(list)
            for r, tt in zip(rs, times):
                by[_week(tt)].append(r)
            groups = list(by.values())
            n_cl, method = len(groups), "week-block"
        else:
            groups = [[r] for r in rs]
        if len(groups) >= 2:
            dist = cluster_bootstrap(groups)
            it = len(dist)
            lo, hi = dist[int(it * alpha / 2)], dist[int(it * (1 - alpha / 2)) - 1]
            lo_adj = dist[max(0, int(it * alpha / 2 / n_tests))]
            p = (sum(1 for x in dist if x <= 0) + 1) / (it + 1)       # one-sided bootstrap p-value
    if n < MIN_TRADES_FOR_EVIDENCE:
        g, he = "insufficient", f"מדגם קטן ({n} עסקאות) — לא ניתן להסיק"
    elif lo_adj is not None and lo_adj > 0 and n_cl < MIN_CLUSTERS_FOR_POSITIVE:
        g, he = "inconclusive", (f"חיובי, אבל רק {n_cl} שבועות בלתי תלויים (צריך {MIN_CLUSTERS_FOR_POSITIVE}) — עדיין לא הוכח")
    elif lo_adj is not None and lo_adj > 0:
        g, he = "positive", "תוחלת חיובית מובהקת (90%, אחרי תיקון לבדיקות מרובות) בבדיקה היסטורית"
    elif lo is not None and lo > 0:
        g, he = "inconclusive", (f"חיובי לפני תיקון לבדיקות מרובות ({n_tests} שיטות נבדקו) — עדיין לא הוכח")
    elif m > 0:
        g, he = "inconclusive", "תוחלת חיובית אך לא מובהקת — לא הוכח"
    else:
        g, he = "negative", "תוחלת שלילית או אפסית — לא להשתמש"
    r4 = (lambda x: None if x is None else round(x, 4))
    return dict(n=n, grade=g, grade_he=he, mean_r=round(m, 4), ci_low=r4(lo), ci_high=r4(hi),
                t_stat=None if t is None else round(t, 2), ci_low_adj=r4(lo_adj), n_tests=n_tests,
                n_clusters=n_cl, p_boot=None if p is None else round(p, 4), method=method)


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


def _times(ts: List[dict]):
    ts = [t for t in ts if t.get("r_multiple") is not None]
    tt = [t.get("entry_time") for t in ts]
    return tt if tt and all(x is not None for x in tt) else None


def summarize(res: dict, benchmark: Optional[Series] = None, fx=None, n_tests: Optional[int] = None) -> dict:
    """n_tests: size of the strategy family for the multiple-testing bound. Default: every strategy the run was
    configured with (res["strategies"]), not only the ones that happened to trade."""
    trades = res["trades"]
    if n_tests is None:
        n_tests = max(1, len(res.get("strategies") or []) or len({t["strategy"] for t in trades}) or 1)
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
                                evidence=evidence(r, _times(ts), n_tests=n_tests))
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
        evidence=evidence(rs, _times(trades), n_tests=n_tests),
        by_strategy=strat_rows,
        benchmark=_benchmark(benchmark, res.get("start"), res.get("end"), fxs) if fxs else None,
    )
