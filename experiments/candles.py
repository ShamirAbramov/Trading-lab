"""Candlestick momentum patterns on real 5-minute bars (~59 sessions, ~600 liquid US stocks).
Each pattern is judged on the bar it completes; entry = next bar's open (+$0.02), stop = pattern low (max 4%),
exit = 2R target, stop, or the close. Only 10:00-15:00 ET signals, price >= $5. Results in R and in % of position,
split by date halves; a pattern 'holds' only if positive in both halves with n >= 50.
  MARU   big green candle: body >= 80% of range, range >= 2x avg range (20 bars), volume >= 2x, close at day high
  3WS    three white soldiers: 3 green bars, each closing higher, bodies >= 60%, above VWAP
  ENGULF bullish engulfing after a pullback, while above VWAP and the day is up >= 1%
  INSIDE inside bar then break of the mother bar high, above VWAP, day up >= 2%
  HAMMER long lower wick (>= 2x body) touching VWAP from above, day up >= 1%
  FLAG   strong push (3 bars +2x ATR) then 2-4 small bars (tight), break of their high"""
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


def outcome(bars, i, stop):
    if i + 1 >= len(bars):
        return None
    entry = bars[i + 1].open + SLIP
    stop = max(stop, entry * 0.96)
    risk = entry - stop
    if risk <= entry * 0.001:
        return None
    tgt = entry + 2 * risk
    for b in bars[i + 1:]:
        if b.low <= stop:
            px = min(stop, b.open)
            return (px - entry - SLIP) / risk, 100 * (px - entry - SLIP) / entry
        if b.high >= tgt:
            px = max(tgt, b.open)
            return (px - entry - SLIP) / risk, 100 * (px - entry - SLIP) / entry
    px = bars[-1].close
    return (px - entry - SLIP) / risk, 100 * (px - entry - SLIP) / entry


def signals(bars, prev_close):
    out = []
    pv = v = 0.0
    for i, b in enumerate(bars):
        pv += (b.high + b.low + b.close) / 3 * b.volume
        v += b.volume
        vwap = pv / v if v else b.close
        if i < 6 or i > 66 or b.close < 5:            # 10:00-15:00 ET
            continue
        rng = [x.high - x.low for x in bars[max(0, i - 20):i]]
        ar = mean(rng) if rng else 0
        av = mean([x.volume for x in bars[max(0, i - 20):i]]) or 1
        up = 100 * (b.close / prev_close - 1)
        hod = max(x.high for x in bars[:i + 1])
        body, r = b.close - b.open, b.high - b.low
        p1, p2 = bars[i - 1], bars[i - 2]
        if r > 0 and body >= 0.8 * r and r >= 2 * ar and b.volume >= 2 * av and b.close >= hod * 0.999:
            out.append(("MARU", i, b.low))
        if all(x.close > x.open and (x.close - x.open) >= 0.6 * max(1e-9, x.high - x.low) for x in (p2, p1, b)) \
                and p2.close < p1.close < b.close and b.close > vwap:
            out.append(("3WS", i, p2.low))
        if p1.close < p1.open and body > 0 and b.open <= p1.close and b.close >= p1.open and b.close > vwap and up >= 1 \
                and bars[i - 3].close > p1.close:
            out.append(("ENGULF", i, min(b.low, p1.low)))
        if p1.high <= p2.high and p1.low >= p2.low and b.high > p2.high and b.close > vwap and up >= 2:
            out.append(("INSIDE", i, p1.low))
        lw = min(b.open, b.close) - b.low
        if abs(body) > 0 and lw >= 2 * abs(body) and b.low <= vwap * 1.002 and b.close > vwap and up >= 1:
            out.append(("HAMMER", i, b.low))
        for k in (2, 3, 4):
            if i - k - 3 < 0:
                continue
            push = bars[i - k - 3:i - k]
            base = bars[i - k:i]
            if push[-1].close - push[0].open >= 2 * ar * 1.5 and max(x.high for x in base) - min(x.low for x in base) <= ar * 1.2 \
                    and b.close > max(x.high for x in base) and b.close > vwap:
                out.append(("FLAG", i, min(x.low for x in base)))
                break
    return out


def main():
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    prov = YahooProvider(http)
    syms = list(full_universe())
    try:
        from tradinglab.data.market_universe import fetch_directory
        syms += sorted(fetch_directory(http))[:2500]
    except Exception as e:
        print("directory failed", e)
    syms = list(dict.fromkeys(syms))
    end = date.today()
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=130), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-20:]) / 20 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 40}
    pick = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6][:600]
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick, workers=8)
    res = defaultdict(list)
    alldays = set()
    for s in pick:
        ok, si = ri.get(s, (False, None))
        if not ok or not getattr(si, "bars", None):
            continue
        daily = rd[s][1].bars
        by = defaultdict(list)
        for b in si.bars:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in by.items():
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if not prior or len(bars) < 70:
                continue
            alldays.add(d)
            seen = set()
            for name, i, stop in signals(bars, prior[-1].close):
                if name in seen:                 # first signal of each pattern per stock per day
                    continue
                seen.add(name)
                o = outcome(bars, i, stop)
                if o:
                    res[name].append((d, *o))
    days = sorted(alldays)
    mid = days[len(days) // 2]
    print(f"sessions {len(days)} {days[0]}..{days[-1]} stocks {len(pick)}")
    for name, x in sorted(res.items()):
        R = [r for _, r, _ in x]
        P = [p for _, _, p in x]
        h1 = [r for d, r, _ in x if d < mid]
        h2 = [r for d, r, _ in x if d >= mid]
        ok = len(x) >= 50 and h1 and h2 and mean(h1) > 0 and mean(h2) > 0
        print(f"RESULT {name:7s} n={len(x):5d} meanR={mean(R):+.3f} avg {mean(P):+.3f}%/trade win {100*sum(r > 0 for r in R)/len(R):4.1f}% "
              f"| halves {mean(h1) if h1 else 0:+.3f} / {mean(h2) if h2 else 0:+.3f}{'  <== holds' if ok else ''}", flush=True)


if __name__ == "__main__":
    main()
