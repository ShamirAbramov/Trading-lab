"""Which moving-average length works? Rule: hold while the close is above its N-day average, cash otherwise
(decision at the close, trade at the next open). Cost 0.1% per switch. Real daily data.
On SPY over 20 years, and on each S&P 500 stock over 10 years (averaged across stocks), vs buy and hold.
"""
import math
import os
import sys
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

LENS = (5, 10, 20, 50, 100, 200)
COST = 0.001


def run(bars, n):
    o = [b.open for b in bars]
    c = [b.close for b in bars]
    eq, peak, mdd, pos, switches = 1.0, 1.0, 0.0, False, 0
    for i in range(200, len(bars) - 1):
        want = c[i] > sum(c[i - n + 1:i + 1]) / n
        if want != pos:
            eq *= 1 - COST
            switches += 1
            # switch at the next open: the overnight move from close i to open i+1 belongs to the old position
            if pos:
                eq *= o[i + 1] / c[i]
            pos = want
            eq *= (c[i + 1] / o[i + 1]) if pos else 1
        else:
            eq *= (c[i + 1] / c[i]) if pos else 1
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    yrs = (len(bars) - 201) / 252
    return eq ** (1 / yrs) - 1, mdd, switches / yrs


def bh(bars):
    c = [b.close for b in bars][200:]
    peak, mdd = c[0], 0.0
    for x in c:
        peak = max(peak, x)
        mdd = min(mdd, x / peak - 1)
    return (c[-1] / c[0]) ** (252 / (len(c) - 1)) - 1, mdd


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    spy = prov.daily("SPY", end - timedelta(days=365 * 20 + 300), end).bars
    c, m = bh(spy)
    print(f"RESULT SPY 20y buy&hold        CAGR {100 * c:+5.1f}%  maxDD {100 * m:6.1f}%", flush=True)
    for n in LENS:
        c, m, s = run(spy, n)
        print(f"RESULT SPY 20y above MA{n:<4d}    CAGR {100 * c:+5.1f}%  maxDD {100 * m:6.1f}%  switches/yr {s:5.1f}", flush=True)
    from tradinglab.data.universe import SP500
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=3650 + 300), end), sorted(SP500), workers=8)
    series = [r.bars for ok, r in res.values() if ok and getattr(r, "bars", None) and len(r.bars) > 2000]
    print(f"stocks with 10y data: {len(series)}", flush=True)
    bhs = [bh(b) for b in series]
    print(f"RESULT STOCKS buy&hold        median CAGR {100 * median(x[0] for x in bhs):+5.1f}%  avg maxDD {100 * mean(x[1] for x in bhs):6.1f}%", flush=True)
    for n in LENS:
        rr = [run(b, n) for b in series]
        beat = 100 * sum(r[0] > h[0] for r, h in zip(rr, bhs)) / len(rr)
        print(f"RESULT STOCKS above MA{n:<4d}    median CAGR {100 * median(x[0] for x in rr):+5.1f}%  avg maxDD {100 * mean(x[1] for x in rr):6.1f}%  "
              f"switches/yr {mean(x[2] for x in rr):5.1f}  beats buy&hold in {beat:4.0f}% of stocks", flush=True)


if __name__ == "__main__":
    main()
