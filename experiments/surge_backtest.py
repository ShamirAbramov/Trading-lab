"""Historical test of the volume-surge idea on the WHOLE US market (every NASDAQ/NYSE common stock).

Event (detected at the close of day t, so nothing from the future is used):
  dollar volume(t) >= 10x the median of the previous 60 sessions AND close(t) >= +10% vs close(t-1)
  stage: early = no such day in the previous 5 sessions and 5-day run < 80%; late = otherwise.
Trade: buy at the OPEN of day t+1, stop = low of day t, exit after 10 sessions (or at the stop; a gap
below the stop exits at that open). Cost: 1% round trip slippage for these thin names (conservative-ish).
Reports mean return, win rate, median, worst decile, by stage and price bucket, early vs late half.
CAVEAT: only stocks listed TODAY are tested — delisted pump-and-dumps are missing, so results are optimistic.
Usage: python experiments/surge_backtest.py [--years 3] [--limit 0]
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.market_universe import fetch_directory  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.01
HOLD = 10


def events_for(bars):
    out = []
    for t in range(61, len(bars) - 1):
        base = median(b.close * b.volume for b in bars[t - 60:t]) or 1.0
        b, p = bars[t], bars[t - 1]
        if p.close <= 0 or b.close * b.volume < 10 * base or b.close < p.close * 1.10:
            continue
        prior = any(x.close * x.volume >= 10 * base for x in bars[t - 5:t])
        run5 = b.close / bars[t - 5].close - 1 if bars[t - 5].close else 0
        stage = "late" if prior or run5 >= 0.8 else "early"
        entry = bars[t + 1].open
        stop = b.low
        if entry <= 0:
            continue
        exit_px, reason = None, "time"
        path = bars[t + 1:t + 1 + HOLD]
        for i, x in enumerate(path):
            if i == 0 and x.open <= stop:
                exit_px, reason = x.open, "gap_stop"
                break
            if x.low <= stop:
                exit_px, reason = (min(stop, x.open) if i else stop), "stop"
                break
        if exit_px is None:
            exit_px = path[-1].close
        ret = exit_px / entry - 1 - COST
        # SHORT "fade": sell short at the next open, stop = surge-day high, cover after HOLD sessions.
        # Borrow fee for hard-to-borrow small caps: assume 100%/yr (~4% for 10 sessions) + 1% slippage.
        sstop, cover = b.high * 1.02, None
        for i, x in enumerate(path):
            if i == 0 and x.open >= sstop:
                cover = x.open
                break
            if x.high >= sstop:
                cover = max(sstop, x.open) if i else sstop
                break
        cover = cover if cover is not None else path[-1].close
        # borrow fee by tier (annualised): <$5 or thin -> 100%, $5-20 -> 20%, >$20 -> 3%
        fee = 1.0 if (b.close < 5 or base < 1e6) else 0.20 if b.close < 20 else 0.03
        sret = (entry - cover) / entry - COST - fee * len(path) / 252
        out.append(dict(day=b.time.date().isoformat(), stage=stage, price=b.close, ratio=b.close * b.volume / base,
                        ret=ret, reason=reason, d1=path[0].close / entry - 1 - COST, sret=sret))
    return out


def summ(ev):
    if not ev:
        return "n=0"
    r = sorted(e["ret"] for e in ev)
    return (f"n={len(r):5d}  mean={100 * mean(r):+6.1f}%  median={100 * median(r):+6.1f}%  win={100 * sum(x > 0 for x in r) / len(r):4.1f}%  "
            f"worst10%={100 * r[len(r) // 10]:+6.1f}%  best10%={100 * r[-len(r) // 10 - 1]:+6.1f}%  next-day mean={100 * mean(e['d1'] for e in ev):+5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    http = HttpClient()
    syms = sorted(fetch_directory(http))
    if a.limit:
        syms = syms[:a.limit]
    print(f"symbols: {len(syms)}", flush=True)
    prov = YahooProvider(http)
    end = date.today()
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=int(365 * a.years)), end), syms, workers=8)
    ev, ok = [], 0
    for sym, (good, s) in res.items():
        if good and getattr(s, "bars", None) and len(s.bars) > 80:
            ok += 1
            for e in events_for(s.bars):
                e["symbol"] = sym
                ev.append(e)
    print(f"loaded {ok}/{len(syms)}; events {len(ev)}", flush=True)
    days = sorted(e["day"] for e in ev)
    mid = days[len(days) // 2] if days else ""
    print("RESULT all            ", summ(ev))
    for st in ("early", "late"):
        sub = [e for e in ev if e["stage"] == st]
        print(f"RESULT {st:6s} all     ", summ(sub))
        print(f"RESULT {st:6s} 1st half", summ([e for e in sub if e["day"] < mid]))
        print(f"RESULT {st:6s} 2nd half", summ([e for e in sub if e["day"] >= mid]))
        for lo, hi, lab in ((0, 1, "<$1"), (1, 5, "$1-5"), (5, 1e9, ">$5")):
            print(f"RESULT {st:6s} {lab:8s}", summ([e for e in sub if lo <= e["price"] < hi]))
        for lo, hi, lab in ((10, 50, "10-50x"), (50, 500, "50-500x"), (500, 1e12, "500x+")):
            print(f"RESULT {st:6s} vol {lab:8s}", summ([e for e in sub if lo <= e["ratio"] < hi]))
    for st in ("early", "late"):
        for lab, sub in (("all", [e for e in ev if e["stage"] == st]),
                         ("1st half", [e for e in ev if e["stage"] == st and e["day"] < mid]),
                         ("2nd half", [e for e in ev if e["stage"] == st and e["day"] >= mid]),
                         ("<$1", [e for e in ev if e["stage"] == st and e["price"] < 1]),
                         (">$5", [e for e in ev if e["stage"] == st and e["price"] >= 5]),
                         (">$5 1st", [e for e in ev if e["stage"] == st and e["price"] >= 5 and e["day"] < mid]),
                         (">$5 2nd", [e for e in ev if e["stage"] == st and e["price"] >= 5 and e["day"] >= mid]),
                         (">$20", [e for e in ev if e["stage"] == st and e["price"] >= 20])):
            r = sorted(e["sret"] for e in sub)
            if r:
                print(f"RESULT SHORT {st:6s} {lab:8s} n={len(r):5d} mean={100 * mean(r):+6.1f}% median={100 * median(r):+6.1f}% "
                      f"win={100 * sum(x > 0 for x in r) / len(r):4.1f}% worst10%={100 * r[len(r) // 10]:+6.1f}%")
    reasons = {}
    for e in ev:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    print("RESULT exits", reasons)


if __name__ == "__main__":
    main()
