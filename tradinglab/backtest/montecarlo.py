"""Monte Carlo on the trade sequence: how much of the result is order/luck?

Resamples realized trade returns (as % of equity at entry, approximated by pnl/start equity)
with replacement and reports the distribution of final return and max drawdown.
"""
from __future__ import annotations

import random
from typing import List


def monte_carlo(pnls_ils: List[float], start_equity: float, runs: int = 2000, seed: int = 7,
                dd_threshold: float = 0.10) -> dict:
    if not pnls_ils:
        return dict(runs=0)
    rng = random.Random(seed)
    n = len(pnls_ils)
    finals, dds = [], []
    for _ in range(runs):
        eq = peak = start_equity
        mdd = 0.0
        for _ in range(n):
            eq += pnls_ils[rng.randrange(n)]
            peak = max(peak, eq)
            mdd = max(mdd, (peak - eq) / peak if peak > 0 else 0)
        finals.append(eq / start_equity - 1)
        dds.append(mdd)
    finals.sort()
    dds.sort()
    pct = lambda xs, q: round(100 * xs[min(len(xs) - 1, int(q * len(xs)))], 2)  # noqa: E731
    return dict(
        runs=runs, trades=n,
        return_p5=pct(finals, 0.05), return_p50=pct(finals, 0.5), return_p95=pct(finals, 0.95),
        maxdd_p50=pct(dds, 0.5), maxdd_p95=pct(dds, 0.95),
        prob_loss_pct=round(100 * sum(1 for f in finals if f < 0) / runs, 1),
        prob_dd_over_pct=round(100 * sum(1 for d in dds if d > dd_threshold) / runs, 1),
        dd_threshold_pct=round(100 * dd_threshold, 1),
    )
