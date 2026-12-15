"""Market regimes for the strategy lab (41-item list, item 20), point in time.

The regime of day i is decided from SPY closes up to day i-1 only, so a strategy can be filtered by it before the
open without seeing the day itself:
  trend   'up' when the previous close is above its 200-day average, 'down' otherwise ('na' before 200 days)
  vol     20-day realized volatility of SPY's daily returns (up to the previous close), ranked against all EARLIER
          values of the same measure (expanding window, at least 252 of them): 'calm' bottom third, 'normal',
          'stormy' top third ('na' before that)
  label   trend + '_' + vol, e.g. 'up_calm'
Research only: nothing here places, changes or blocks a trade."""
from __future__ import annotations

from typing import Dict

import numpy as np

MIN_HISTORY = 252


def _sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def spy_regimes(close: np.ndarray) -> Dict[str, np.ndarray]:
    c = np.asarray(close, dtype=float)
    n = len(c)
    s200 = _sma(c, 200)
    ret = np.concatenate([[np.nan], c[1:] / c[:-1] - 1])
    vol = np.full(n, np.nan)
    for i in range(21, n):
        vol[i] = np.nanstd(ret[i - 19:i + 1]) * np.sqrt(252)
    trend = np.full(n, "na", dtype=object)
    vlab = np.full(n, "na", dtype=object)
    hist = []
    for i in range(1, n):
        j = i - 1                                   # yesterday's close decides today's regime
        if np.isfinite(s200[j]):
            trend[i] = "up" if c[j] > s200[j] else "down"
        if np.isfinite(vol[j]):
            if len(hist) >= MIN_HISTORY:
                lo, hi = np.percentile(hist, [100 / 3, 200 / 3])
                vlab[i] = "calm" if vol[j] <= lo else ("stormy" if vol[j] > hi else "normal")
            hist.append(vol[j])
    label = np.array([f"{t}_{v}" if t != "na" and v != "na" else "na" for t, v in zip(trend, vlab)], dtype=object)
    return dict(trend=trend, vol=vlab, label=label)


def for_dates(spy_dates: np.ndarray, spy_close: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Regime label for arbitrary trading dates (datetime64[D]); 'na' where SPY has no row for the day."""
    rg = spy_regimes(spy_close)["label"]
    idx = np.searchsorted(spy_dates, dates)
    ok = (idx < len(spy_dates)) & (spy_dates[np.minimum(idx, len(spy_dates) - 1)] == dates)
    return np.where(ok, rg[np.minimum(idx, len(spy_dates) - 1)], "na")
