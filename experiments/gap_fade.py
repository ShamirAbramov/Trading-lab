"""Fading failed big gaps intraday (non-momentum, both directions), real 5-minute bars, ~60 sessions.

GAP-UP FADE (short): stock opens >= +5% above yesterday's close. After the first 15 minutes, if the price is back
below the opening price AND below VWAP, short at that bar's close. Stop = high of day so far (+0.1%), max 8%.
Exit: target = 2R or half-gap fill (whichever comes first) else at the close.
GAP-DOWN BOUNCE (long): mirror image for opens <= -5% that are back above the open and VWAP after 15 minutes.
Costs: $0.02/share each way + 0.05% borrow for shorts. R = net P&L / initial risk. Halves split by date.
"""
from __future__ import annotations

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

SLIP = 0.02


def trade(bars, prev_close, side, after=3, gap_min=5.0):
    o = bars[0].open
    gap = 100 * (o / prev_close - 1)
    if (side == "short" and gap < gap_min) or (side == "long" and gap > -gap_min):
        return None
    pv = v = 0.0
    hod, lod = bars[0].high, bars[0].low
    for i, b in enumerate(bars):
        pv += (b.high + b.low + b.close) / 3 * b.volume
        v += b.volume
        vw = pv / v if v else b.close
        hod, lod = max(hod, b.high), min(lod, b.low)
        if i + 1 < after:
            continue
        if i + 1 > 12:                                   # only the first hour
            return None
        if side == "short" and b.close < o and b.close < vw:
            e = b.close
            stop = min(hod * 1.001, e * 1.08)
            risk = stop - e
            tgt = max(e - 2 * risk, e - (o - prev_close) / 2)
            return _run(bars[i + 1:], e, stop, tgt, risk, -1, gap)
        if side == "long" and b.close > o and b.close > vw:
            e = b.close
            stop = max(lod * 0.999, e * 0.92)
            risk = e - stop
            tgt = min(e + 2 * risk, e + (prev_close - o) / 2)
            return _run(bars[i + 1:], e, stop, tgt, risk, +1, gap)
    return None


def _run(after, e, stop, tgt, risk, d, gap):
    if risk <= 0:
        return None
    borrow = 0.0005 * e if d < 0 else 0.0
    for x in after:
        if (d < 0 and x.high >= stop) or (d > 0 and x.low <= stop):
            px = max(stop, x.open) if d < 0 else min(stop, x.open)
            return dict(R=(d * (px - e) - 2 * SLIP - borrow) / risk, gap=gap)
        if (d < 0 and x.low <= tgt) or (d > 0 and x.high >= tgt):
            return dict(R=(d * (tgt - e) - 2 * SLIP - borrow) / risk, gap=gap)
    px = after[-1].close if after else e
    return dict(R=(d * (px - e) - 2 * SLIP - borrow) / risk, gap=gap)


def main():
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    prov = YahooProvider(http)
    syms = list(full_universe())
    try:
        from tradinglab.data.market_universe import fetch_directory
        syms += sorted(fetch_directory(http))[:3000]
    except Exception as e:
        print("directory failed", e)
    syms = list(dict.fromkeys(syms))
    end = date.today()
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=130), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-20:]) / 20 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 40}
    pick = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 3e6][:900]
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick, workers=8)
    out = defaultdict(list)
    for s in pick:
        ok, si = ri.get(s, (False, None))
        if not ok or not getattr(si, "bars", None) or s in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        daily = rd[s][1].bars
        by = defaultdict(list)
        for b in si.bars:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in sorted(by.items()):
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if len(prior) < 5 or len(bars) < 30 or prior[-1].close < 3:
                continue
            for side in ("short", "long"):
                t = trade(bars, prior[-1].close, side)
                if t:
                    t.update(day=d)
                    out[side].append(t)
    for side, name in (("short", "GAP-UP FADE (short)"), ("long", "GAP-DOWN BOUNCE (long)")):
        v = sorted(out[side], key=lambda t: t["day"])
        if not v:
            print(f"RESULT {name} n=0")
            continue
        mid = v[len(v) // 2]["day"]
        r = [t["R"] for t in v]
        h1 = [t["R"] for t in v if t["day"] < mid]
        h2 = [t["R"] for t in v if t["day"] >= mid]
        big = [t["R"] for t in v if abs(t["gap"]) >= 10]
        print(f"RESULT {name:24s} n={len(r):4d} meanR={mean(r):+.3f} win={100 * sum(x > 0 for x in r) / len(r):4.1f}% "
              f"ILS/trade@500={500 * mean(r):+6.0f} | 1st {mean(h1):+.3f} ({len(h1)}) 2nd {mean(h2):+.3f} ({len(h2)}) | "
              f"gap>=10%: n={len(big)} meanR={mean(big) if big else 0:+.3f}", flush=True)


if __name__ == "__main__":
    main()
