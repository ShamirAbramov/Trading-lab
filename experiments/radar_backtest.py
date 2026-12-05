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


def run_day_stop(bars, prev_close, adv, spy_weak_at, stop_atr=None, target_r=2.0):
    """Enter WITH the breakout: a buy-stop rests just above the high of day once a stock qualifies (up 2%+, above
    VWAP, relative volume 1.5x+ using data up to the previous bar). Filled the moment price trades through it
    (or at the open if it gaps over). Stop / 2R target from the radar rules; stop first if the fill bar
    also touches the stop; exit at the close."""
    out, used = [], set()
    o = cal.session(cal.to_et(bars[0].time).date())[0]
    for i in range(3, len(bars) - 1):
        lv = radar.arm_levels(bars[:i], prev_close, adv)
        if not lv or round(lv["hod"], 2) in used:
            continue
        mins = (bars[i].time - o).total_seconds() / 60
        trigger = lv["hod"] * (1 + radar.BREAK_MARGIN)
        b = bars[i]
        if b.high < trigger:
            continue
        # qualify on information BEFORE the break (previous bar close and volume so far)
        q = dict(price=trigger, day_volume=sum(x.volume for x in bars[:i]))
        e = radar.check("X", lv, q, mins, min_minutes=5, market_weak=spy_weak_at.get(bars[i - 1].time))
        if not e:
            continue
        used.add(round(lv["hod"], 2))
        entry = max(trigger, b.open)
        stop, target = e["stop"], e["target"]
        if stop_atr is not None:                         # wider, volatility-based stop below the broken level
            atr = lv.get("atr5") or entry * 0.004
            stop = min(lv["hod"] - stop_atr * atr, entry * 0.995)
            stop = max(stop, entry * 0.94)               # never more than 6% away
            target = entry + target_r * (entry - stop) if target_r else 1e12
        risk = entry - stop
        if risk <= 0:
            continue
        exit_px, exit_t = None, None
        if b.low <= stop:
            exit_px, exit_t = stop, b.time + timedelta(minutes=5)
        else:
            for x in bars[i + 1:]:
                if x.low <= stop:
                    exit_px, exit_t = min(stop, x.open), x.time + timedelta(minutes=5)
                    break
                if x.high >= target:
                    exit_px, exit_t = max(target, x.open), x.time + timedelta(minutes=5)
                    break
        if exit_px is None:
            exit_px = bars[-1].close if b.high < target else target
            exit_t = bars[-1].time + timedelta(minutes=5) if b.high < target else b.time + timedelta(minutes=5)
        out.append(dict(grade=e["grade"], R=(exit_px - entry - SLIP) / risk, score=e["score"], rvol=e["rvol"], mins=mins,
                        t=b.time, exit_t=exit_t, spy_up=None if e.get("market_weak") is None else not e["market_weak"]))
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
    # ---- enter WITH the breakout (buy-stop at the level) instead of the next bar
    stop_tr = []
    spy_weak_at = {k: (not v) for k, v in spy_ok.items()}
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
            if len(prior) < 21 or len(bars) < 30:
                continue
            for t in run_day_stop(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak_at):
                t.update(symbol=s, day=d.isoformat())
                stop_tr.append(t)
    # ---- stop width: how far below the breakout (in 5-minute ATRs), with a 2R target or hold to the close
    for k in (1.5,):
        for tr_ in (2.0,):
            res = []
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
                    if len(prior) < 21 or len(bars) < 30:
                        continue
                    for t in run_day_stop(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak_at,
                                          stop_atr=k, target_r=tr_):
                        t.update(symbol=s, day=d.isoformat())
                        res.append(t)
            for lab, f in (("first2h", lambda t: t["mins"] <= 120),
                           ("first2h relstr", lambda t: t["mins"] <= 120 and t["spy_up"] is False)):
                x = [t for t in res if f(t)]
                dd = defaultdict(float)
                for t in x:
                    dd[t["day"]] += 100 * t["R"]
                # ---- what came AFTER good / bad breakout days (does it persist?)
                dd_mean = defaultdict(list)
                for t in x:
                    dd_mean[t["day"]].append(t["R"])
                seq = [(d, mean(v)) for d, v in sorted(dd_mean.items())]
                for look in (1, 3, 5):
                    after_good, after_bad = [], []
                    for j in range(look, len(seq)):
                        prev = sum(m for _, m in seq[j - look:j]) / look
                        (after_good if prev > 0 else after_bad).append(seq[j][1])
                    if after_good and after_bad:
                        print(f"RESULT AFTER {lab:15s} last {look}d good -> next day meanR {mean(after_good):+.3f} "
                              f"(days {len(after_good)}, green {sum(v > 0 for v in after_good)}) | last {look}d bad -> "
                              f"{mean(after_bad):+.3f} (days {len(after_bad)}, green {sum(v > 0 for v in after_bad)})", flush=True)
                # within a day, CAUSAL: at each entry, look only at breakouts of that day already CLOSED before it
                byday = defaultdict(list)
                for t in x:
                    byday[t["day"]].append(t)
                cond = defaultdict(list)
                for d, v in byday.items():
                    v.sort(key=lambda t: t["t"])
                    for t in v:
                        done = [u for u in v if u["exit_t"] <= t["t"]]
                        if not done:
                            cond["first of day (nothing closed yet)"].append(t)
                            continue
                        last = max(done, key=lambda u: u["exit_t"])
                        cond["last closed was a WIN" if last["R"] > 0 else "last closed was a LOSS"].append(t)
                        net = sum(u["R"] for u in done)
                        cond["day so far NET POSITIVE" if net > 0 else "day so far NET NEGATIVE"].append(t)
                for kk, vv in cond.items():
                    halves = f"1st {mean([t['R'] for t in vv if t['day'] < mid] or [0]):+.3f} ({sum(t['day'] < mid for t in vv)}) | 2nd {mean([t['R'] for t in vv if t['day'] >= mid] or [0]):+.3f} ({sum(t['day'] >= mid for t in vv)})"
                    print(f"RESULT CAUSAL {lab:15s} {kk:34s} n={len(vv):4d} meanR={mean(t['R'] for t in vv):+.3f} "
                          f"win={100 * sum(t['R'] > 0 for t in vv) / len(vv):4.1f}% | {halves}", flush=True)
                print(f"RESULT WIDESTOP {k}ATR tgt={tr_} {lab:15s} {st(x)} | 1st {st([t for t in x if t['day'] < mid])} | "
                      f"2nd {st([t for t in x if t['day'] >= mid])} | book {sum(dd.values()):+.0f} ILS green {sum(v > 0 for v in dd.values())} red {sum(v < 0 for v in dd.values())}", flush=True)
    for lab, f in (("ALL", lambda t: True), ("A", lambda t: t["grade"] == "A"),
                   ("first2h", lambda t: t["mins"] <= 120), ("first2h relstr", lambda t: t["mins"] <= 120 and t["spy_up"] is False),
                   ("open 5-30m", lambda t: t["mins"] <= 30), ("30-120m", lambda t: 30 < t["mins"] <= 120)):
        x = [t for t in stop_tr if f(t)]
        dd = defaultdict(float)
        for t in x:
            dd[t["day"]] += 100 * t["R"]
        print(f"RESULT STOPENTRY {lab:15s} {st(x)} | 1st {st([t for t in x if t['day'] < mid])} | 2nd {st([t for t in x if t['day'] >= mid])} "
              f"| book {sum(dd.values()):+.0f} ILS, days {len(dd)}, green {sum(v > 0 for v in dd.values())} red {sum(v < 0 for v in dd.values())}")
    for g in ("A", "B"):
        x = [t for t in trades if t["grade"] == g]
        print(f"RESULT grade {g}: all {st(x)} | 1st {st([t for t in x if t['day'] < mid])} | 2nd {st([t for t in x if t['day'] >= mid])}")
    for lab, f in (("rvol>=3", lambda t: t["rvol"] >= 3), ("score>=80", lambda t: t["score"] >= 80),
                   ("first 2h", lambda t: t["mins"] <= 120), ("after 2h", lambda t: t["mins"] > 120)):
        x = [t for t in trades if t["grade"] == "A" and f(t)]
        print(f"RESULT A {lab:10s} {st(x)}")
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
