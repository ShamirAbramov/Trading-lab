"""Intraday Tel Aviv vs New York, ~58 days of real 5-minute bars (Yahoo keeps 60 days).

All day long, each dual-listed stock's Tel Aviv price is compared with the price implied by its LIVE New York quote
(pre-market from 11:00 Israel time, the regular session from 16:30) x the usual ratio (median of the previous 250
days) x the live USD/ILS. When Tel Aviv is >= X% away from it and the New York quote is fresh (<= 15 minutes old), we
enter at the NEXT 5-minute bar's open, one trade per stock per window, and exit when Tel Aviv reaches the implied price
(take profit) or at the last bar of the day. 0.2% round-trip cost. Windows: the open (10:00-10:30, today's robot),
mid-day (10:30-16:25, New York pre-market only) and New York open (16:30-17:05). Read-only research.
"""
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import MIN_TURNOVER_ILS, PAIRS, ratio  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
UTC = timezone.utc
COST = 0.2
PAIRS = dict(PAIRS, FORTY="FORTY.TA")


def raw_5m(prov, sym, prepost):
    js = prov._get(f"{prov.BASE}{sym}?range=59d&interval=5m&includePrePost={'true' if prepost else 'false'}", ttl=600)
    r = (js.get("chart") or {}).get("result") or []
    if not r:
        return []
    r = r[0]
    q = ((r.get("indicators") or {}).get("quote") or [{}])[0]
    out = []
    for i, t in enumerate(r.get("timestamp") or []):
        o, h, l, c = (q.get(k, [None])[i] if i < len(q.get(k) or []) else None for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c) or min(o, h, l, c) <= 0:
            continue
        out.append((datetime.fromtimestamp(t, UTC), o, h, l, c))
    return out


def window(t_il):
    m = t_il.hour * 60 + t_il.minute
    if 10 * 60 <= m < 10 * 60 + 30:
        return "open"
    if 10 * 60 + 30 <= m < 16 * 60 + 25:
        return "midday"
    if 16 * 60 + 30 <= m <= 17 * 60 + 5:
        return "ny_open"
    return None


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    daily = {s: r for s, (ok, r) in pmap(lambda s: prov.daily(s, end - timedelta(days=420), end).bars, syms, workers=6).items() if ok}
    us5 = {s: r for s, (ok, r) in pmap(lambda s: raw_5m(prov, s, True), list(PAIRS), workers=6).items() if ok}
    ta5 = {s: r for s, (ok, r) in pmap(lambda s: raw_5m(prov, s, False), list(PAIRS.values()), workers=6).items() if ok}
    fx5 = raw_5m(prov, "ILS=X", False)
    fx_t = [x[0] for x in fx5]
    import bisect
    trades = []
    for us, ta in PAIRS.items():
        U, T, F = daily.get(us), daily.get(ta), daily.get("ILS=X")
        UB, TB = us5.get(us) or [], ta5.get(ta) or []
        if not U or not T or not F or not UB or not TB:
            print("skip", us, flush=True)
            continue
        ut = [x[0] for x in UB]
        by = defaultdict(list)
        for x in TB:
            by[x[0].astimezone(IL).date()].append(x)
        for d, bars in sorted(by.items()):
            k = ratio([b for b in U if b.time.date() < d], [b for b in T if b.time.date() < d],
                      [b for b in F if b.time.date() < d])
            pt = [b for b in T if b.time.date() < d]
            if not k or len(pt) < 20:
                continue
            unit = 100.0 if k > 20 else 1.0
            if median(b.close * b.volume / unit for b in pt[-20:]) < MIN_TURNOVER_ILS:
                continue
            done = set()
            for i in range(len(bars) - 1):
                t, o, h, l, c = bars[i]
                w = window(t.astimezone(IL))
                if not w or w in done:
                    continue
                j = bisect.bisect_right(ut, t) - 1                  # last New York quote at or before this bar's open
                jf = bisect.bisect_right(fx_t, t) - 1
                if j < 0 or jf < 0 or t - ut[j] > timedelta(minutes=15):
                    continue
                if w == "open":                                    # the robot: the open vs last night's close (j may be pre-market)
                    pass
                implied = UB[j][4] * k * fx5[jf][4]
                ref = c if w != "open" else o
                dev = 100 * (implied / ref - 1)
                for X in (1.0, 1.5, 2.0):
                    key = (w, X)
                    if key in done or not (X <= abs(dev) < 6.0):
                        continue
                    done.add(key)
                    s = 1 if dev > 0 else -1
                    entry = bars[i + 1][1] if w != "open" else o
                    ex = None
                    for x in bars[i + 1:]:
                        if (s > 0 and x[2] >= implied) or (s < 0 and x[3] <= implied):
                            ex = implied
                            break
                    if ex is None:
                        ex = bars[-1][4]
                    trades.append(dict(sym=us, day=d.isoformat(), w=w, X=X, ret=s * 100 * (ex / entry - 1) - COST))
                if all((w, X) in done for X in (1.0, 1.5, 2.0)):
                    done.add(w)
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2] if days else ""
    print("RESULT days", len(days), days[0] if days else "", days[-1] if days else "", flush=True)
    for w in ("open", "midday", "ny_open"):
        for X in (1.0, 1.5, 2.0):
            xs = [t for t in trades if t["w"] == w and t["X"] == X]
            if not xs:
                print("RESULT", w, X, "n=0", flush=True)
                continue
            a = [t["ret"] for t in xs if t["day"] < mid]
            b = [t["ret"] for t in xs if t["day"] >= mid]
            print("RESULT", w, f"min {X}%", f"n={len(xs)} avg={mean(t['ret'] for t in xs):+.3f}% win={100 * mean(t['ret'] > 0 for t in xs):.0f}%",
                  f"halves {mean(a) if a else 0:+.3f} {mean(b) if b else 0:+.3f}", flush=True)


if __name__ == "__main__":
    main()
