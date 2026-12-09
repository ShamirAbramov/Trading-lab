"""How to make MORE per breakout trade: exit variants on the live A-rule, real 5-minute bars (~60 sessions).

Entry and stop are exactly the live rule (buy-stop at the break, stop 1.5 x 5-min ATR below the broken level,
max 6%, first 2 hours, A = the last breakout of the day that already CLOSED was a winner — causal per variant).
Exit variants (all exit at the close at the latest, stop first if a bar touches both):
  T2 / T3 / T4      fixed target at 2R / 3R / 4R (live = T2)
  CLOSE             no target, hold to the close
  TRAIL1 / TRAIL2   no target; after +1R the stop trails the highest high by 1 / 2 ATR
  HALF2+TRAIL       sell half at 2R, the rest: stop to breakeven, trail by 2 ATR
  HALF2+CLOSE       sell half at 2R, the rest: stop to breakeven, hold to the close
R per trade is net of $0.02/share. 'ILS/trade' = mean R x 100 ILS risk. Halves split by date.
"""
from __future__ import annotations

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
FIVE = timedelta(minutes=5)
VARIANTS = {
    "T2 (live)": dict(target=2.0),
    "T3": dict(target=3.0),
    "T4": dict(target=4.0),
    "CLOSE": dict(),
    "TRAIL1": dict(trail=1.0),
    "TRAIL2": dict(trail=2.0),
    "HALF2+TRAIL2": dict(target=2.0, partial=0.5, trail=2.0, be=True),
    "HALF2+CLOSE": dict(target=2.0, partial=0.5, be=True),
}


def simulate(after, entry, stop, atr, target=None, partial=None, trail=None, be=False, end=None, arm_r=1.0,
             stop_pct=None, target_pct=None, max_bars=None):
    """end = 'lowbreak' (a 5-min close below the previous candle's low) or 'ema9' (a close below the 9-candle
    average) — the move is over; both only after the trade is +arm_r R in profit (0 = from the start)."""
    if stop_pct:
        stop = entry * (1 - stop_pct / 100)
    risk = entry - stop
    tgt = entry + target * risk if target else (entry * (1 + target_pct / 100) if target_pct else None)
    qty, realized, cur, hh, half_done = 1.0, 0.0, stop, entry, False
    ema, prev = None, None
    for n_bar, x in enumerate(after):
        if max_bars and n_bar >= max_bars:                     # time exit: sell at this bar's open
            return (realized + qty * (x.open - entry) - SLIP) / risk, x.time
        if x.low <= cur:
            px = min(cur, x.open)
            return (realized + qty * (px - entry) - SLIP) / risk, x.time + FIVE
        ema = x.close if ema is None else ema + (x.close - ema) * 0.2
        if end and hh - entry >= arm_r * risk and prev is not None and (
                (end == "lowbreak" and x.close < prev.low) or (end == "ema9" and x.close < ema)):
            return (realized + qty * (x.close - entry) - SLIP) / risk, x.time + FIVE
        prev = x
        if tgt and not half_done and x.high >= tgt:
            px = max(tgt, x.open)
            if not partial:
                return (px - entry - SLIP) / risk, x.time + FIVE
            realized += partial * (px - entry)
            qty -= partial
            half_done = True
            if be:
                cur = max(cur, entry)
        hh = max(hh, x.high)
        if trail and hh - entry >= risk:
            cur = max(cur, hh - trail * atr)
    px = after[-1].close if after else entry
    return (realized + qty * (px - entry) - SLIP) / risk, (after[-1].time if after else None)


def pattern_features(pre, b, lv, atr, prev_close, mins):
    """What the chart looked like just BEFORE the breakout candle (all known at the break)."""
    level = lv["hod"]
    last6 = pre[-6:]
    rng6 = (max(x.high for x in last6) - min(x.low for x in last6)) / atr if atr else 0          # tightness (base)
    touches = sum(1 for x in pre[-12:] if x.high >= level * 0.997)                               # tests of the level
    v_recent = sum(x.volume for x in pre[-3:]) / 3
    v_before = sum(x.volume for x in pre[-15:-3]) / max(1, len(pre[-15:-3]))
    lows = [x.low for x in last6]
    higher_lows = sum(1 for a, c in zip(lows, lows[1:]) if c >= a) / max(1, len(lows) - 1)
    pv = v = 0.0
    for x in pre:
        pv += (x.high + x.low + x.close) / 3 * x.volume
        v += x.volume
    vwap = pv / v if v else level
    pull = (level - min(x.low for x in pre[-12:])) / atr if atr else 0                         # depth of the pullback
    return dict(tight=rng6, touches=touches, dryup=v_recent / v_before if v_before else 1, higher_lows=higher_lows,
                ext_vwap=100 * (level / vwap - 1), up_pct=100 * (level / prev_close - 1), pull=pull, mins=mins,
                break_vol=(b.volume / v_before) if v_before else 1)


def day_trades(bars, prev_close, adv, spy_weak_at):
    out, used = [], set()
    o = cal.session(cal.to_et(bars[0].time).date())[0]
    for i in range(3, len(bars) - 1):
        lv = radar.arm_levels(bars[:i], prev_close, adv)
        if not lv or round(lv["hod"], 2) in used:
            continue
        mins = (bars[i].time - o).total_seconds() / 60
        if mins > radar.A_LAST_MINUTE:
            break
        trigger = lv["hod"] * (1 + radar.BREAK_MARGIN)
        b = bars[i]
        if b.high < trigger:
            continue
        q = dict(price=trigger, day_volume=sum(x.volume for x in bars[:i]))
        e = radar.check("X", lv, q, mins, min_minutes=5, market_weak=spy_weak_at.get(bars[i - 1].time))
        if not e:
            continue
        used.add(round(lv["hod"], 2))
        entry = max(trigger, b.open)
        atr = lv.get("atr5") or entry * 0.004
        stop = max(min(lv["hod"] - radar.STOP_ATR * atr, entry * 0.995), entry * 0.94)
        if entry - stop <= 0:
            continue
        res = {}
        for name, kw in VARIANTS.items():
            vs = entry * (1 - kw["stop_pct"] / 100) if kw.get("stop_pct") else stop
            if b.low <= vs:                                     # stopped inside the fill bar
                res[name] = ((vs - entry - SLIP) / (entry - vs), b.time + FIVE)
            else:
                res[name] = simulate(bars[i + 1:], entry, stop, atr, **kw)
        out.append(dict(t=b.time, mins=mins, res=res, gap=100 * (bars[0].open / prev_close - 1),
                        rvol=e.get("rvol"), up=e.get("change_pct"), entry=entry, stop=stop,
                        feat=pattern_features(bars[:i], b, lv, atr, prev_close, mins)))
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
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick + ["SPY"], workers=8)
    spy_weak_at = {}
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
                spy_weak_at[b.time] = b.close <= (pv / v if v else b.close)
    trades = []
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
            for t in day_trades(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak_at):
                t.update(symbol=s, day=d.isoformat())
                trades.append(t)
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    print(f"symbols {len(pick)}; sessions {len(days)}; first-2h breakouts {len(trades)}", flush=True)
    for name in VARIANTS:
        # causal A rule under THIS variant's own exits: last breakout of the day closed before entry was a win
        byday = defaultdict(list)
        for t in trades:
            byday[t["day"]].append(t)
        a = []
        for d, v in byday.items():
            v.sort(key=lambda t: t["t"])
            for t in v:
                done = [u for u in v if u["res"][name][1] <= t["t"]]
                if done and max(done, key=lambda u: u["res"][name][1])["res"][name][0] > 0:
                    a.append((t["day"], t["res"][name][0]))
        if not a:
            print(f"RESULT {name:14s} n=0")
            continue
        r = [x for _, x in a]
        wins = [x for x in r if x > 0]
        h1 = [x for d, x in a if d < mid]
        h2 = [x for d, x in a if d >= mid]
        print(f"RESULT {name:14s} n={len(r):4d} meanR={mean(r):+.3f} ILS/trade={100 * mean(r):+6.1f} win={100 * len(wins) / len(r):4.1f}% "
              f"avgWin={mean(wins) if wins else 0:+.2f}R best={max(r):+.2f}R total={100 * sum(r):+.0f} ILS | "
              f"1st {mean(h1) if h1 else 0:+.3f} ({len(h1)}) 2nd {mean(h2) if h2 else 0:+.3f} ({len(h2)})", flush=True)
        if name.startswith("T2"):   # does the opening gap (pre-market move) matter? all first-2h breakouts and A only
            alla = [(t["day"], t["gap"], t["res"][name][0]) for t in trades]
            aset = {(d, x) for d, x in a}
            for lab, lo, hi in (("gap < 0", -99, 0), ("gap 0..2%", 0, 2), ("gap 2..5%", 2, 5), ("gap >= 5%", 5, 999)):
                g_all = [r for d, gp, r in alla if lo <= gp < hi]
                g_a = [x for d, x in a if any(lo <= t["gap"] < hi and t["day"] == d and t["res"][name][0] == x for t in trades)]
                if g_all:
                    print(f"RESULT GAP {lab:10s} all first-2h n={len(g_all):4d} meanR={mean(g_all):+.3f} | "
                          f"A n={len(g_a):3d} meanR={mean(g_a) if g_a else 0:+.3f}", flush=True)


if __name__ == "__main__":
    main()
