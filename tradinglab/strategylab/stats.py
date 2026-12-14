"""Statistics for strategies and accounts (spec section 12) + multiple-testing control (section 11)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def _streak(neg: np.ndarray) -> int:
    best = cur = 0
    for x in neg:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def day_bootstrap(r: np.ndarray, day: np.ndarray, iters: int = 2000, seed: int = 1) -> np.ndarray:
    """Bootstrap of the mean R resampling whole days (trades on one day are correlated)."""
    if len(r) == 0:
        return np.array([np.nan])
    u, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, weights=r)
    c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    k = len(u)
    idx = rng.integers(0, k, size=(iters, k))
    return s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)


def summary(R: np.ndarray, day: np.ndarray, ret: Optional[np.ndarray] = None, iters: int = 2000) -> Dict:
    R = np.asarray(R, dtype=float)
    ok = np.isfinite(R)
    R, day = R[ok], np.asarray(day)[ok]
    n = len(R)
    if n == 0:
        return dict(n=0)
    order = np.argsort(day, kind="stable")
    Rs = R[order]
    w, l = R[R > 0], R[R <= 0]
    dist = day_bootstrap(R, day, iters)
    lo, hi = np.nanpercentile(dist, [2.5, 97.5])
    p = (np.sum(dist <= 0) + 1) / (len(dist) + 1)
    u, inv = np.unique(day, return_inverse=True)
    daily = np.bincount(inv, weights=R)
    sh = daily.mean() / daily.std() * np.sqrt(252) if len(daily) > 5 and daily.std() > 0 else np.nan
    dn = daily[daily < 0]
    so = daily.mean() / dn.std() * np.sqrt(252) if len(dn) > 5 and dn.std() > 0 else np.nan
    cum = np.cumsum(Rs)
    dd = float(np.max(np.maximum.accumulate(np.concatenate([[0], cum]))[1:] - cum)) if n else 0.0
    out = dict(n=int(n), days=int(len(u)), exp_r=float(R.mean()), ci_lo=float(lo), ci_hi=float(hi), p=float(p),
               win=float((R > 0).mean()), avg_win=float(w.mean()) if len(w) else None,
               avg_loss=float(l.mean()) if len(l) else None,
               pf=float(w.sum() / -l.sum()) if len(l) and l.sum() < 0 else None,
               max_dd_r=dd, sharpe=float(sh), sortino=float(so), max_loss_streak=_streak(Rs <= 0),
               total_r=float(R.sum()))
    if ret is not None:
        rr = np.asarray(ret, dtype=float)[ok]
        out["avg_ret_pct"] = float(100 * np.nanmean(rr))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return [float(x) for x in adj]


def bh(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg false discovery rate adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for k, i in enumerate(order):
        rank = m - k
        run = min(run, p[i] * m / rank)
        adj[i] = run
    return [float(x) for x in adj]


def monte_carlo_dd(daily_pnl: np.ndarray, start: float, iters: int = 2000, seed: int = 2) -> Dict:
    """Reshuffle (bootstrap) the daily P&L: distribution of final equity and max drawdown."""
    x = np.asarray(daily_pnl, dtype=float)
    if len(x) < 5:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(iters, len(x)))
    paths = start + np.cumsum(x[idx], axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.full((iters, 1), start), paths], axis=1), axis=1)[:, 1:]
    dd = ((peak - paths) / peak).max(axis=1)
    fin = paths[:, -1]
    return dict(final_p5=float(np.percentile(fin, 5)), final_p50=float(np.percentile(fin, 50)),
                final_p95=float(np.percentile(fin, 95)), dd_p50_pct=float(100 * np.percentile(dd, 50)),
                dd_p95_pct=float(100 * np.percentile(dd, 95)), prob_loss=float((fin < start).mean()))
