"""New idea for New York: hold the big index funds only OVERNIGHT (buy at the close, sell at the next open).
~10 years of daily bars, real data. Costs per round trip: 0.02% (fund spread) and 0.10% (a typical small broker).
Compared with holding all day (open -> close) and with plain buy-and-hold. Per-year results. Read-only research."""
import os
import sys
from datetime import date, timedelta
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def cagr(rets):
    eq = 1.0
    for r in rets:
        eq *= 1 + r
    yrs = len(rets) / 252
    return 100 * (eq ** (1 / yrs) - 1) if yrs > 0 and eq > 0 else None


def maxdd(rets):
    eq = peak = 1.0
    dd = 0.0
    for r in rets:
        eq *= 1 + r
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    return 100 * dd


prov = YahooProvider(HttpClient())
end = date.today()
for sym in ("SPY", "QQQ", "IWM", "DIA"):
    b = prov.daily(sym, end - timedelta(days=3700), end).bars
    on = [b[i].open / b[i - 1].close - 1 for i in range(1, len(b))]
    intra = [b[i].close / b[i].open - 1 for i in range(1, len(b))]
    hold = [b[i].close / b[i - 1].close - 1 for i in range(1, len(b))]
    sma = [mean(x.close for x in b[max(0, i - 200):i]) if i >= 200 else None for i in range(len(b))]
    on_trend = [r if sma[i] and b[i - 1].close > sma[i] else 0.0 for i, r in zip(range(1, len(b)), on)]
    years = sorted({x.time.year for x in b[1:]})
    line = {}
    for y in years:
        idx = [i for i in range(1, len(b)) if b[i].time.year == y]
        line[y] = (round(100 * sum(on[i - 1] - 0.0002 for i in idx), 1), round(100 * sum(hold[i - 1] for i in idx), 1))
    for cost in (0.0002, 0.001):
        o = [r - cost for r in on]
        ot = [r - cost if r != 0.0 else 0.0 for r in on_trend]
        print("RESULT", sym, f"cost {cost * 100:.2f}%", "days", len(on),
              "overnight CAGR", round(cagr(o), 1), "maxDD", round(maxdd(o), 1), "sharpe", round(mean(o) / pstdev(o) * 252 ** 0.5, 2),
              "| overnight+trend CAGR", round(cagr(ot), 1), "maxDD", round(maxdd(ot), 1),
              "| intraday CAGR", round(cagr([r - cost for r in intra]), 1),
              "| hold CAGR", round(cagr(hold), 1), "maxDD", round(maxdd(hold), 1), flush=True)
    print("RESULT", sym, "per year (overnight net 0.02% , hold) %", line, flush=True)
