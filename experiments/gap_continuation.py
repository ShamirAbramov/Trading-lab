"""Big gap-up continuation ("gap and go"): stocks that open >= GAP% above yesterday's close with heavy volume.
Long only. Entry = buy-stop above the high of the first N 5-min bars (opening range), stop = low of that range
(max 8%), exit at 2R target or the close. Real 5-min bars (~59 sessions), costs $0.02/share. Halves by date.
Today's (9.12) AVAV +17.5% gap then +12%, CHWY +20% then +9% motivated this — one day proves nothing."""
from __future__ import annotations
import os, sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.stocks_in_play import sessions  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

SLIP = 0.02


def trade(bars, n_or, target_r):
    rng = bars[:n_or]
    hi, lo = max(b.high for b in rng), min(b.low for b in rng)
    stop = max(lo, hi * 0.92)
    risk = hi - stop
    if risk <= 0:
        return None
    tgt = hi + target_r * risk if target_r else None
    entry = None
    for b in bars[n_or:]:
        if entry is None:
            if b.high < hi:
                continue
            entry = max(hi, b.open)
            if b.low <= stop:
                return (stop - entry - SLIP) / risk
            if tgt and b.high >= tgt:
                return (tgt - entry - SLIP) / risk
            continue
        if b.low <= stop:
            return (min(stop, b.open) - entry - SLIP) / risk
        if tgt and b.high >= tgt:
            return (max(tgt, b.open) - entry - SLIP) / risk
    return None if entry is None else (bars[-1].close - entry - SLIP) / risk


def main():
    from tradinglab.data.universe import full_universe
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(full_universe())
    res_d = pmap(lambda s: prov.daily(s, end - timedelta(days=120), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in ser.bars[-20:]) / 20 for s, (ok, ser) in res_d.items()
          if ok and getattr(ser, "bars", None) and len(ser.bars) > 30}
    syms = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1])[:1200] if v >= 10e6]
    res_i = pmap(lambda s: prov.intraday(s, "5m", 59), syms, workers=8)
    out = defaultdict(list)
    days = set()
    for s in syms:
        ok_i, si = res_i.get(s, (False, None))
        if not ok_i or not getattr(si, "bars", None):
            continue
        daily = res_d[s][1].bars
        ss = sessions(si.bars)
        fv = {d: b[0].volume for d, b in ss.items() if b}
        for d, bars in ss.items():
            days.add(d)
            if len(bars) < 30:
                continue
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if not prior:
                continue
            gap = 100 * (bars[0].open / prior[-1].close - 1)
            pv = [v for dd, v in fv.items() if dd < d][-14:]
            if len(pv) < 8 or not sum(pv) or bars[0].open < 3:
                continue
            rvol = bars[0].volume / (sum(pv) / len(pv))
            for g in (5, 8, 12):
                if gap < g or rvol < 3:
                    continue
                for n_or in (1, 3, 6):
                    for tr in (2, 0):
                        r = trade(bars, n_or, tr)
                        if r is not None:
                            out[(g, n_or, tr)].append((d, r, s))
    days = sorted(days)
    mid = days[len(days) // 2]
    print(f"sessions {len(days)} {days[0]}..{days[-1]} symbols {len(syms)}")

    def st(x):
        if not x:
            return "n=0"
        r = [v for _, v, _ in x]
        return f"n={len(r):3d} meanR={mean(r):+.3f} win={100*sum(v > 0 for v in r)/len(r):4.1f}%"
    for k in sorted(out):
        x = out[k]
        print(f"RESULT gap>={k[0]:2d}% OR={k[1]*5:2d}min {'2R' if k[2] else 'close'} | all {st(x)} | "
              f"1st {st([y for y in x if y[0] < mid])} | 2nd {st([y for y in x if y[0] >= mid])}")


if __name__ == "__main__":
    main()
