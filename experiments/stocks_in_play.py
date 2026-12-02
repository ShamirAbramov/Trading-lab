"""Intraday momentum — "stocks in play" opening-range breakout (fast trades, flat by the close).

Published idea (Zarattini & Aziz, 2023): trade the 5-minute opening range breakout ONLY on the stocks with the
highest relative volume at the open (the "stocks in play"), in the direction of the first candle, stop at
10% of the 14-day ATR, exit at the close. Tested here on real 5-minute bars (Yahoo keeps ~60 days):
  * each day, first 5-min bar of every stock: RVOL = its volume / average first-bar volume of the previous 14 days
  * filters: price >= $5, 14-day ATR >= $0.50, RVOL >= 1, avg $volume >= $20M
  * pick the top K by RVOL (K = 5 / 10 / 20); first bar green -> buy stop at its high; red -> short stop at its low
  * stop = 10% of ATR (and a 5% / 20% variant), exit at the last bar of the session; costs: $0.02/share round trip
Results in R (1R = entry-to-stop risk), long and short separately, early vs late half of the period.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

SLIP = 0.02          # $ per share round trip (spread + slippage + commission)


def sessions(bars):
    by = defaultdict(list)
    for b in bars:
        by[cal.to_et(b.time).date()].append(b)
    return dict(sorted(by.items()))


def atr14(daily, d):
    prior = [b for b in daily if cal.to_et(b.time).date() < d][-15:]
    if len(prior) < 15:
        return None
    trs = [max(prior[i].high - prior[i].low, abs(prior[i].high - prior[i - 1].close), abs(prior[i].low - prior[i - 1].close))
           for i in range(1, len(prior))]
    return sum(trs) / len(trs), sum(b.close * b.volume for b in prior[1:]) / 14


def trade(day_bars, side, atr, stop_frac):
    b0 = day_bars[0]
    if side > 0:
        entry_lvl, stop = b0.high, b0.high - stop_frac * atr
    else:
        entry_lvl, stop = b0.low, b0.low + stop_frac * atr
    risk = abs(entry_lvl - stop)
    if risk <= 0:
        return None
    entered, entry = False, None
    for b in day_bars[1:]:
        if not entered:
            if side > 0 and b.high >= entry_lvl:
                entered, entry = True, max(entry_lvl, b.open)
            elif side < 0 and b.low <= entry_lvl:
                entered, entry = True, min(entry_lvl, b.open)
            else:
                continue
            # stop inside the entry bar (conservative)
            if (side > 0 and b.low <= stop) or (side < 0 and b.high >= stop):
                return (stop - entry) * side / risk - SLIP / risk
            continue
        if side > 0 and b.low <= stop:
            return (min(stop, b.open) - entry) / risk - SLIP / risk
        if side < 0 and b.high >= stop:
            return (entry - max(stop, b.open)) / risk - SLIP / risk
    if not entered:
        return None
    return (day_bars[-1].close - entry) * side / risk - SLIP / risk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    from tradinglab.data.universe import full_universe
    syms = list(full_universe())
    prov = YahooProvider(HttpClient())
    end = date.today()
    res_d = pmap(lambda s: prov.daily(s, end - timedelta(days=120), end), syms, workers=8)
    dv = {}
    for s, (ok, ser) in res_d.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 30:
            dv[s] = sum(b.close * b.volume for b in ser.bars[-20:]) / 20
    syms = [s for s, _ in sorted(dv.items(), key=lambda kv: -kv[1])[:a.n]]
    res_i = pmap(lambda s: prov.intraday(s, "5m", 59), syms, workers=8)
    data = {}
    for s in syms:
        ok_i, si = res_i.get(s, (False, None))
        ok_d, sd = res_d.get(s, (False, None))
        if ok_i and ok_d and getattr(si, "bars", None):
            data[s] = (sessions(si.bars), sd.bars)
    print(f"loaded {len(data)} symbols with 5-min bars", flush=True)
    days = sorted({d for ss, _ in data.values() for d in ss})
    first_vol = {s: {d: b[0].volume for d, b in ss.items() if b} for s, (ss, _) in data.items()}
    out = defaultdict(list)          # (K, stop_frac, side) -> [(day, R)]
    for d in days:
        cands = []
        for s, (ss, daily) in data.items():
            bars = ss.get(d)
            if not bars or len(bars) < 20:
                continue
            prev = [v for dd, v in first_vol[s].items() if dd < d][-14:]
            if len(prev) < 10 or not sum(prev):
                continue
            rvol = bars[0].volume / (sum(prev) / len(prev))
            at = atr14(daily, d)
            if not at:
                continue
            atr, adv = at
            if bars[0].open < 5 or atr < 0.5 or rvol < 1 or adv < 20e6:
                continue
            side = 1 if bars[0].close > bars[0].open else -1 if bars[0].close < bars[0].open else 0
            if side:
                cands.append((rvol, s, side, atr, bars))
        cands.sort(reverse=True)
        for K in (5, 10, 20):
            for sf in (0.05, 0.10, 0.20):
                for rv, s, side, atr, bars in cands[:K]:
                    r = trade(bars, side, atr, sf)
                    if r is not None:
                        out[(K, sf, side)].append((d, r))
    mid = days[len(days) // 2] if days else None
    print(f"sessions {len(days)} from {days[0] if days else None} to {days[-1] if days else None}")

    def st(x):
        if not x:
            return "n=0"
        r = [v for _, v in x]
        return f"n={len(r):4d} meanR={mean(r):+.3f} win={100 * sum(v > 0 for v in r) / len(r):4.1f}% totalR={sum(r):+7.1f}"
    for K in (5, 10, 20):
        for sf in (0.05, 0.10, 0.20):
            for side, lab in ((1, "LONG "), (-1, "SHORT")):
                x = out[(K, sf, side)]
                print(f"RESULT top{K:<2d} stop{int(sf * 100):>2d}%ATR {lab} all {st(x)} | 1st {st([y for y in x if y[0] < mid])} | 2nd {st([y for y in x if y[0] >= mid])}")
            both = out[(K, sf, 1)] + out[(K, sf, -1)]
            print(f"RESULT top{K:<2d} stop{int(sf * 100):>2d}%ATR BOTH  all {st(both)} | 1st {st([y for y in both if y[0] < mid])} | 2nd {st([y for y in both if y[0] >= mid])}")


if __name__ == "__main__":
    main()
