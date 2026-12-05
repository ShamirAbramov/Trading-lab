"""Replay the LIVE breakout radar (tradinglab/radar.py, unchanged rules) on the last ~60 days of real 5-minute bars.

For each stock and session: at every 5-minute bar close, levels are armed from the bars BEFORE it (high of day,
VWAP, ATR, previous close, 20-day average volume) and radar.check() runs on that bar's close with the day's
cumulative volume — exactly what the 1-minute watch does, at 5-minute resolution. First event per armed level.
Trade: enter at the NEXT bar's open, stop / 2R target from the event, exit at the close. Stop first if a bar
touches both. Cost: $0.02/share round trip. Reports R per trade for grade A and B, both halves, and the
breakouts-only book (100 ILS risk per A trade): total, per day, % of days traded.
"""
from __future__ import annotations

import argparse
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


def run_day(bars, prev_close, adv):
    out, used = [], set()
    o = cal.session(cal.to_et(bars[0].time).date())[0]
    for i in range(1, len(bars) - 1):
        lv = radar.arm_levels(bars[:i], prev_close, adv) if i >= 3 else (
            dict(hod=max(b.high for b in bars[:i]), orb_high=bars[0].high, vwap=None,
                 atr5=max(b.high - b.low for b in bars[:i]), prev_close=prev_close, adv=adv) if i >= 1 else None)
        if not lv or round(lv["hod"], 2) in used:
            continue
        mins = (bars[i].time - o).total_seconds() / 60 + 5
        q = dict(price=bars[i].close, day_volume=sum(b.volume for b in bars[:i + 1]))
        e = radar.check("X", lv, q, mins, min_minutes=5)
        if not e:
            continue
        used.add(round(lv["hod"], 2))
        entry = bars[i + 1].open
        stop, target = e["stop"], e["target"]
        if entry <= stop:
            continue
        risk = e["price"] - stop
        exit_px = None
        for b in bars[i + 1:]:
            if b.low <= stop:
                exit_px = min(stop, b.open)
                break
            if b.high >= target:
                exit_px = max(target, b.open)
                break
        if exit_px is None:
            exit_px = bars[-1].close
        out.append(dict(grade=e["grade"], R=(exit_px - entry - SLIP) / risk, score=e["score"], rvol=e["rvol"], mins=mins,
                        t=bars[i].time))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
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
    pick = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6][:a.n]
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick, workers=8)
    trades = []
    for s in pick:
        ok, si = ri.get(s, (False, None))
        if not ok or not getattr(si, "bars", None):
            continue
        daily = rd[s][1].bars
        by = defaultdict(list)
        for b in si.bars:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in sorted(by.items()):
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if len(prior) < 21 or len(bars) < 30:
                continue
            adv = sum(b.volume for b in prior[-20:]) / 20
            for t in run_day(bars, prior[-1].close, adv):
                t.update(symbol=s, day=d.isoformat())
                trades.append(t)
    days = sorted({t["day"] for t in trades}) or [""]
    all_days = days
    mid = days[len(days) // 2]
    print(f"symbols {len(pick)}; sessions {len(days)}; events {len(trades)}")

    def st(x):
        r = [t["R"] for t in x]
        return f"n={len(r):4d} meanR={mean(r):+.3f} win={100 * sum(v > 0 for v in r) / len(r):4.1f}%" if r else "n=0"
    for g in ("A", "B"):
        x = [t for t in trades if t["grade"] == g]
        print(f"RESULT grade {g}: all {st(x)} | 1st {st([t for t in x if t['day'] < mid])} | 2nd {st([t for t in x if t['day'] >= mid])}")
    for lab, f in (("rvol>=3", lambda t: t["rvol"] >= 3), ("score>=80", lambda t: t["score"] >= 80),
                   ("first 2h", lambda t: t["mins"] <= 120), ("after 2h", lambda t: t["mins"] > 120)):
        x = [t for t in trades if t["grade"] == "A" and f(t)]
        print(f"RESULT A {lab:10s} {st(x)}")
    # market filter: SPY above its own VWAP at the moment of the breakout
    spy_ok = {}
    okS, sS = ri.get("SPY", (False, None))
    if okS and getattr(sS, "bars", None):
        byd = defaultdict(list)
        for b in sS.bars:
            byd[cal.to_et(b.time).date()].append(b)
        for d, bars in byd.items():
            pv = v = 0.0
            for b in bars:
                pv += (b.high + b.low + b.close) / 3 * b.volume
                v += b.volume
                spy_ok[b.time] = b.close > (pv / v if v else b.close)
    for t in trades:
        t["spy_up"] = spy_ok.get(t["t"])
    variants = {
        "open 5-30m": lambda t: t["mins"] <= 30,
        "open 30-60m": lambda t: 30 < t["mins"] <= 60,
        "60-120m": lambda t: 60 < t["mins"] <= 120,
        "open 5-30m relstr": lambda t: t["mins"] <= 30 and t["spy_up"] is False,
        "first60 relstr": lambda t: t["mins"] <= 60 and t["spy_up"] is False,
        "first120 relstr": lambda t: t["mins"] <= 120 and t["spy_up"] is False,
        "first60 rvol3": lambda t: t["mins"] <= 60 and t["rvol"] >= 3,
        "A first2h": lambda t: t["grade"] == "A" and t["mins"] <= 120,
        "A first2h+SPY": lambda t: t["grade"] == "A" and t["mins"] <= 120 and t["spy_up"],
        "A+SPY": lambda t: t["grade"] == "A" and t["spy_up"],
        "A first2h no SPY": lambda t: t["grade"] == "A" and t["mins"] <= 120 and t["spy_up"] is False,
        "any first2h+SPY": lambda t: t["mins"] <= 120 and t["spy_up"],
    }
    for lab, f in variants.items():
        x = [t for t in trades if f(t)]
        print(f"RESULT V {lab:18s} all {st(x)} | 1st {st([t for t in x if t['day'] < mid])} | 2nd {st([t for t in x if t['day'] >= mid])}")
        for cap in (2,):
            per, kept = defaultdict(list), []
            for t in sorted(x, key=lambda t: t["t"]):
                if len(per[t["day"]]) < cap:
                    per[t["day"]].append(t)
                    kept.append(t)
            tot = sum(100 * t["R"] for t in kept)
            dd = defaultdict(float)
            for t in kept:
                dd[t["day"]] += 100 * t["R"]
            print(f"RESULT V {lab:18s} cap{cap}/day: trades {len(kept)} total {tot:+.0f} ILS; days traded {len(dd)}/{len(all_days)}; "
                  f"green {sum(v > 0 for v in dd.values())} red {sum(v < 0 for v in dd.values())} | "
                  f"1st {sum(100 * t['R'] for t in kept if t['day'] < mid):+.0f} 2nd {sum(100 * t['R'] for t in kept if t['day'] >= mid):+.0f}")
    a_tr = [t for t in trades if t["grade"] == "A"]
    per = defaultdict(float)
    for t in a_tr:
        per[t["day"]] += 100 * t["R"]
    all_days = sorted({t["day"] for t in trades})
    print(f"RESULT BOOK (A only, 100 ILS risk): total={sum(per.values()):+.0f} ILS over {len(all_days)} sessions; "
          f"days traded {len(per)}/{len(all_days)}; green {sum(v > 0 for v in per.values())} red {sum(v < 0 for v in per.values())}; "
          f"avg per session {sum(per.values()) / max(1, len(all_days)):+.0f} ILS; trades/day {len(a_tr) / max(1, len(all_days)):.1f}")


if __name__ == "__main__":
    main()
