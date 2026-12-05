"""Out-of-sample check of the calibrated radar on ~2 YEARS of hourly bars (the 60-day 5-minute replay was used to
pick the rules; this period is mostly data the rules never saw).

Rules exactly as live (tradinglab/radar.py): new high of day, up >= 2%, above VWAP, time-of-day relative volume
>= 1.5x, buy-stop entry AT the break, stop 1.5 ATR below the level (ATR of the last 14 hourly bars, scaled to
5-minute ATR by /sqrt(12)), 2R target, exit at the close. Variants: first 2 hours only; relative strength
(SPY below its VWAP at the previous bar). Coarser than live (hourly), so a robustness check, not a replica.
Results per half-year to see whether it depends on the market period.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import radar  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

SLIP = 0.02
PESSIMISTIC = "--optimistic" not in sys.argv


def hourly(prov, sym):
    url = f"{prov.BASE}{sym}?range=729d&interval=60m&includePrePost=false"
    return prov.parse(sym, prov._get(url, ttl=3600), "60m")


def by_day(bars):
    d = defaultdict(list)
    for b in bars:
        d[cal.to_et(b.time).date()].append(b)
    return dict(sorted(d.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--optimistic", action="store_true")
    a = ap.parse_args()
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    prov = YahooProvider(http)
    syms = list(full_universe())
    end = date.today()
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=800), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-60:]) / 60 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 300}
    pick = [s for s, _ in sorted(dv.items(), key=lambda kv: -kv[1])[:a.n]]
    if "SPY" not in pick:
        pick.append("SPY")
    rh = pmap(lambda s: hourly(prov, s), pick, workers=8)
    spy_weak = {}
    okS, sS = rh.get("SPY", (False, None))
    if okS:
        for d, bars in by_day(sS.bars).items():
            pv = v = 0.0
            for b in bars:
                pv += (b.high + b.low + b.close) / 3 * b.volume
                v += b.volume
                spy_weak[b.time] = b.close < (pv / v if v else b.close)
    trades = []
    for s in pick:
        ok, sh = rh.get(s, (False, None))
        if not ok or not getattr(sh, "bars", None) or s in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        daily = rd[s][1].bars
        allb = sh.bars
        days = by_day(allb)
        prev_bars = []
        for d, bars in days.items():
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            hist = prev_bars[-14:]
            prev_bars.extend(bars)
            if len(prior) < 21 or len(bars) < 5 or len(hist) < 14:
                continue
            prev_close, adv = prior[-1].close, sum(b.volume for b in prior[-20:]) / 20
            atr5 = mean(b.high - b.low for b in hist) / math.sqrt(12)
            o = cal.session(d)[0]
            used = set()
            for i in range(1, len(bars) - 1):
                seen = bars[:i]
                hod = max(b.high for b in seen)
                if round(hod, 2) in used:
                    continue
                pv = sum((b.high + b.low + b.close) / 3 * b.volume for b in seen)
                vv = sum(b.volume for b in seen)
                lv = dict(hod=hod, vwap=pv / vv if vv else None, atr5=atr5, prev_close=prev_close, adv=adv)
                trigger = hod * (1 + radar.BREAK_MARGIN)
                b = bars[i]
                if b.high < trigger:
                    continue
                mins = (b.time - o).total_seconds() / 60 + 5
                e = radar.check(s, lv, dict(price=trigger, day_volume=vv), mins, min_minutes=5,
                                market_weak=spy_weak.get(bars[i - 1].time))
                if not e:
                    continue
                used.add(round(hod, 2))
                entry = max(trigger, b.open)
                stop = max(min(hod - 1.5 * atr5, entry * 0.995), entry * 0.94)
                risk = entry - stop
                if risk <= 0:
                    continue
                target = entry + 2 * risk
                # hourly bars: the fill bar's low may have happened BEFORE the break -> two bounds
                exit_px = stop if (b.low <= stop and PESSIMISTIC) else None
                if exit_px is None:
                    for x in bars[i + 1:]:
                        if x.low <= stop:
                            exit_px = min(stop, x.open)
                            break
                        if x.high >= target:
                            exit_px = max(target, x.open)
                            break
                if exit_px is None:
                    exit_px = target if b.high >= target else bars[-1].close
                trades.append(dict(day=d.isoformat(), R=(exit_px - entry - SLIP) / risk, mins=mins,
                                   relstr=e.get("market_weak") is True, half=f"{d.year}H{1 if d.month <= 6 else 2}"))
    print(f"symbols {len(pick)}; trades {len(trades)}")

    def st(x):
        r = [t["R"] for t in x]
        if not r:
            return "n=0"
        dd = defaultdict(float)
        for t in x:
            dd[t["day"]] += 100 * t["R"]
        return (f"n={len(r):5d} meanR={mean(r):+.3f} win={100 * sum(v > 0 for v in r) / len(r):4.1f}% "
                f"book={sum(dd.values()):+8.0f} ILS green={sum(v > 0 for v in dd.values())} red={sum(v < 0 for v in dd.values())}")
    groups = {"ALL": lambda t: True, "first2h": lambda t: t["mins"] <= 125,
              "first2h relstr": lambda t: t["mins"] <= 125 and t["relstr"], "relstr any time": lambda t: t["relstr"]}
    for lab, f in groups.items():
        x = [t for t in trades if f(t)]
        print(f"RESULT H {lab:16s} {st(x)}")
        for h in sorted({t["half"] for t in x}):
            print(f"RESULT H {lab:16s}   {h}: {st([t for t in x if t['half'] == h])}")


if __name__ == "__main__":
    main()
