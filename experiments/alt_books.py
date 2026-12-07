"""Non-momentum strategy books on real daily data (10 years), net of costs, vs SPY buy-and-hold.

1. REVERSAL  — every Friday close buy the 20 S&P 500 stocks with the WORST 5-day return (only those above their
               200-day average = a dip inside an uptrend), hold one week (exit next Friday close). Cost 0.2%/turnover.
2. LOWVOL    — every month-end hold the 30 S&P 500 stocks with the LOWEST 1-year daily volatility, equal weight.
3. TURN      — calendar effect on SPY: hold SPY only from the last session of each month through the 3rd session of
               the next month, otherwise cash. Cost 0.1% per round trip.
4. REVERSAL+ — same as 1 but only when SPY itself is above its 200-day average.
Reports CAGR, max drawdown, Sharpe, time in market, and both halves. Survivorship bias: today's S&P 500 list.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date, timedelta
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def stats(name, rets, per_year):
    if not rets:
        print(f"RESULT {name:12s} n=0")
        return
    def one(rr):
        eq, peak, mdd = 1.0, 1.0, 0.0
        for r in rr:
            eq *= 1 + r
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
        yrs = len(rr) / per_year
        cagr = eq ** (1 / yrs) - 1 if yrs > 0 and eq > 0 else -1
        sh = mean(rr) / pstdev(rr) * math.sqrt(per_year) if pstdev(rr) > 0 else 0
        return cagr, mdd, sh
    rr = [r for _, r in rets]
    c, m, s = one(rr)
    h = len(rr) // 2
    c1, _, _ = one(rr[:h])
    c2, _, _ = one(rr[h:])
    inm = 100 * sum(1 for r in rr if r != 0) / len(rr)
    print(f"RESULT {name:12s} periods={len(rr):4d} CAGR={100 * c:+6.1f}% maxDD={100 * m:6.1f}% Sharpe={s:4.2f} "
          f"in_market={inm:4.0f}% | 1st half {100 * c1:+6.1f}% 2nd half {100 * c2:+6.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=10)
    a = ap.parse_args()
    from tradinglab.data.universe import full_universe
    syms = sorted(set(full_universe()) | {"SPY"})
    prov = YahooProvider(HttpClient())
    end = date.today()
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=int(365 * a.years) + 320), end), syms, workers=8)
    C = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 300:
            C[s] = {b.time.date(): b.close for b in ser.bars}
    spy = C["SPY"]
    dates = sorted(spy)
    idx = {d: i for i, d in enumerate(dates)}
    print(f"loaded {len(C)} symbols, {len(dates)} sessions", flush=True)
    stocks = [s for s in C if s != "SPY" and len(s) <= 5]

    def close(s, i):
        return C[s].get(dates[i]) if 0 <= i < len(dates) else None

    def sma(s, i, n):
        v = [close(s, j) for j in range(i - n + 1, i + 1)]
        v = [x for x in v if x]
        return sum(v) / len(v) if len(v) >= n * 0.9 else None

    start = 260
    # --- SPY buy & hold (weekly / monthly granularity for comparison)
    fridays = [i for i in range(start, len(dates) - 1) if dates[i + 1].isocalendar()[1] != dates[i].isocalendar()[1]]
    bh_w = [(dates[i], spy[dates[j]] / spy[dates[i]] - 1) for i, j in zip(fridays, fridays[1:])]
    stats("SPY weekly", bh_w, 52)

    # --- 1 + 4: weekly reversal
    for name, regime in (("REVERSAL", False), ("REVERSAL+", True)):
        rets, held = [], set()
        for i, j in zip(fridays, fridays[1:]):
            if regime:
                s200 = sum(spy[dates[k]] for k in range(i - 199, i + 1)) / 200
                if spy[dates[i]] < s200:
                    rets.append((dates[i], -0.002 * (len(held) > 0)))
                    held = set()
                    continue
            cand = []
            for s in stocks:
                c0, c5 = close(s, i), close(s, i - 5)
                if not c0 or not c5:
                    continue
                m200 = sma(s, i, 200)
                if m200 and c0 > m200:
                    cand.append((c0 / c5 - 1, s))
            cand.sort()
            pick = [s for _, s in cand[:20]]
            rs = [close(s, j) / close(s, i) - 1 for s in pick if close(s, j) and close(s, i)]
            turnover = len(set(pick) ^ held) / max(1, 2 * len(pick))
            rets.append((dates[i], (mean(rs) if rs else 0.0) - 0.002 * 2 * turnover))
            held = set(pick)
        stats(name, rets, 52)

    # --- 2: low volatility, monthly
    mends = [i for i in range(start, len(dates) - 1) if dates[i + 1].month != dates[i].month]
    bh_m = [(dates[i], spy[dates[j]] / spy[dates[i]] - 1) for i, j in zip(mends, mends[1:])]
    stats("SPY monthly", bh_m, 12)
    rets, held = [], set()
    for i, j in zip(mends, mends[1:]):
        cand = []
        for s in stocks:
            v = [close(s, k) for k in range(i - 252, i + 1)]
            if None in v:
                continue
            r = [v[k + 1] / v[k] - 1 for k in range(len(v) - 1)]
            cand.append((pstdev(r), s))
        cand.sort()
        pick = [s for _, s in cand[:30]]
        rs = [close(s, j) / close(s, i) - 1 for s in pick if close(s, j)]
        turnover = len(set(pick) ^ held) / max(1, 2 * len(pick))
        rets.append((dates[i], (mean(rs) if rs else 0.0) - 0.002 * 2 * turnover))
        held = set(pick)
    stats("LOWVOL", rets, 12)

    # --- 3: turn of the month on SPY (daily returns; cash otherwise)
    rets = []
    for i in range(start, len(dates) - 1):
        d, nxt = dates[i], dates[i + 1]
        # position held over the night i -> i+1 when i is the last session of a month or one of the first 2 of the next
        last_of_month = nxt.month != d.month
        k = 0
        while i - k - 1 >= 0 and dates[i - k - 1].month == d.month:
            k += 1
        in_pos = last_of_month or k <= 1          # k = index of session within its month (0-based)
        r = spy[nxt] / spy[d] - 1 if in_pos else 0.0
        if in_pos and last_of_month:
            r -= 0.001                             # one round trip per month
        rets.append((d, r))
    stats("TURN (SPY)", rets, 252)
    stats("SPY daily", [(dates[i], spy[dates[i + 1]] / spy[dates[i]] - 1) for i in range(start, len(dates) - 1)], 252)


if __name__ == "__main__":
    main()
