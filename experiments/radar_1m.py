"""The radar on 1-MINUTE candles (what the live system effectively does: it checks every minute).

Yahoo keeps 1-minute bars for ~30 days (7 days per request), so this covers the last ~4 weeks.
Per stock and session, at each 1-minute bar: levels from the bars BEFORE it (high of day, VWAP, 5-minute ATR
from the 1-minute bars, previous close, 20-day average volume); qualify with radar.check() on information
before the break; buy-stop AT the break (filled at the level, or the open if the minute gaps over); stop 1.5
ATR below the level (6% cap), 2R target, exit at the close; stop first if a minute touches both.
Reports all / first 2h / relative strength / 5-30 min, per week, and the breakouts-only book in ILS.
"""
from __future__ import annotations

import argparse
import os
import sys
import time as _t
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import radar  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

SLIP = 0.02


def minute_bars(prov, sym, days=29):
    out = []
    now = int(_t.time())
    for k in range(0, days, 7):
        p2 = now - k * 86400
        p1 = p2 - 7 * 86400
        url = f"{prov.BASE}{sym}?period1={p1}&period2={p2}&interval=1m&includePrePost=false"
        try:
            out += prov.parse(sym, prov._get(url, ttl=3600), "1m").bars
        except Exception:
            pass
    seen, uniq = set(), []
    for b in sorted(out, key=lambda b: b.time):
        if b.time not in seen:
            seen.add(b.time)
            uniq.append(b)
    return uniq


def atr5_from_1m(bars):
    fives = [bars[i:i + 5] for i in range(0, len(bars) - 4, 5)][-14:]
    trs = [max(x.high for x in g) - min(x.low for x in g) for g in fives]
    return mean(trs) if trs else None


def run_day(bars, prev_close, adv, spy_weak_at):
    out, used = [], set()
    o = cal.session(cal.to_et(bars[0].time).date())[0]
    pv = vv = 0.0
    hod = 0.0
    for i in range(len(bars) - 1):
        if i:
            pb = bars[i - 1]
            pv += (pb.high + pb.low + pb.close) / 3 * pb.volume
            vv += pb.volume
            hod = max(hod, pb.high)
        if i < 5 or round(hod, 2) in used:
            continue
        b = bars[i]
        trigger = hod * (1 + radar.BREAK_MARGIN)
        if b.high < trigger:
            continue
        lv = dict(hod=hod, vwap=pv / vv if vv else None, atr5=atr5_from_1m(bars[:i]), prev_close=prev_close, adv=adv)
        mins = (b.time - o).total_seconds() / 60
        e = radar.check("X", lv, dict(price=trigger, day_volume=vv), mins, min_minutes=5,
                        market_weak=spy_weak_at.get(bars[i - 1].time))
        if not e:
            continue
        used.add(round(hod, 2))
        entry = max(trigger, b.open)
        stop = max(min(hod - radar.STOP_ATR * (lv["atr5"] or entry * 0.004), entry * 0.995), entry * 0.94)
        risk = entry - stop
        if risk <= 0:
            continue
        target = entry + 2 * risk
        exit_px = None
        for x in bars[i:]:
            lo_hit = x.low <= stop if x is not b else (b.close < stop or (b.low <= stop and b.open >= trigger))
            if lo_hit:
                exit_px = min(stop, x.open) if x is not b else stop
                break
            if x.high >= target:
                exit_px = max(target, x.open) if x is not b else target
                break
        if exit_px is None:
            exit_px = bars[-1].close
        out.append(dict(R=(exit_px - entry - SLIP) / risk, mins=mins, grade=e["grade"],
                        relstr=e.get("market_weak") is True, day=cal.to_et(b.time).date().isoformat()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    syms = list(full_universe())
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=80), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-20:]) / 20 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 30}
    pick = [s for s, _ in sorted(dv.items(), key=lambda kv: -kv[1])[:a.n]]
    if "SPY" not in pick:
        pick.append("SPY")
    rm = pmap(lambda s: minute_bars(prov, s), pick, workers=8)

    def by_day(bars):
        d = defaultdict(list)
        for b in bars:
            d[cal.to_et(b.time).date()].append(b)
        return d
    spy_weak = {}
    ok, sb = rm.get("SPY", (False, []))
    if ok:
        for d, bars in by_day(sb).items():
            pv = v = 0.0
            for b in bars:
                pv += (b.high + b.low + b.close) / 3 * b.volume
                v += b.volume
                spy_weak[b.time] = b.close < (pv / v if v else b.close)
    trades, sess = [], set()
    for s in pick:
        ok, bars_all = rm.get(s, (False, []))
        if not ok or not bars_all or s in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        daily = rd[s][1].bars
        for d, bars in sorted(by_day(bars_all).items()):
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if len(prior) < 21 or len(bars) < 200:
                continue
            sess.add(d)
            trades += run_day(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak)
    days = sorted(sess)
    print(f"symbols {len(pick)}; sessions {len(days)} ({days[0] if days else ''} .. {days[-1] if days else ''}); breakouts {len(trades)}")

    def st(x):
        r = [t["R"] for t in x]
        if not r:
            return "n=0"
        dd = defaultdict(float)
        for t in x:
            dd[t["day"]] += 100 * t["R"]
        return (f"n={len(r):4d} meanR={mean(r):+.3f} win={100 * sum(v > 0 for v in r) / len(r):4.1f}% "
                f"book={sum(dd.values()):+7.0f} ILS days={len(dd)} green={sum(v > 0 for v in dd.values())} red={sum(v < 0 for v in dd.values())}")
    groups = {"ALL": lambda t: True, "first2h": lambda t: t["mins"] <= 120, "5-30m": lambda t: t["mins"] <= 30,
              "30-120m": lambda t: 30 < t["mins"] <= 120, "first2h relstr": lambda t: t["mins"] <= 120 and t["relstr"],
              "A (live rule)": lambda t: t["grade"] == "A"}
    for lab, f in groups.items():
        x = [t for t in trades if f(t)]
        print(f"RESULT 1M {lab:15s} {st(x)}")
        wk = defaultdict(list)
        for t in x:
            wk[date.fromisoformat(t["day"]).isocalendar()[1]].append(t)
        print(f"RESULT 1M {lab:15s} by week: " + " | ".join(f"w{k}: {mean(v2['R'] for v2 in v):+.2f} ({len(v)})" for k, v in sorted(wk.items())))


if __name__ == "__main__":
    main()
