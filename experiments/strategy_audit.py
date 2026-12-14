"""Audit stage 3 (14.12): the four opening-momentum setups, each on its own, with the live rules and no look-ahead.

Data: Yahoo 5-minute bars incl. pre-market prices (~59 sessions, the most Yahoo keeps), S&P 500 + liquid extras
(today's members: some survivorship bias). Day filter as live: price $5-100, open 3%+ above yesterday's close,
first candle volume 2x+ the same candle on the previous 5-14 sessions, SPY and QQQ above their VWAP and the stock
stronger than QQQ at the signal. Signals on CLOSED candles; the fill is the NEXT candle's open + slippage
(never the breakout level); exits only on candles after the fill; stop first when stop and target share a candle;
out at 15:55. Entries until 11:30 ET. Portfolio: 0.5% risk per trade incl. costs on a 20,000 ILS account,
at most 3 open, one trade per stock per day.
Per setup: trades, win %, average win/loss, expectancy in R and ILS, profit factor, max drawdown, longest losing
streak, a 95% bootstrap interval of the expectancy, by entry hour, by market (SPY up / down on the day), first half vs
second half. Costs per round trip 0.1 / 0.25 / 0.5 %. Sensitivity: gap 2/3/5 %, RVOL 1.5/2/3, target 1.5/2/3 R.
News type: not in free history, so not reported. Read-only research.
"""
import os
import random
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402
from tradinglab.missed import signals, vwap  # noqa: E402

ACCOUNT, RISK, FX = 20000.0, 0.005, 3.3
SLIP = 0.0005


class B:
    __slots__ = ("time", "open", "high", "low", "close", "volume")

    def __init__(self, t, o, h, l, c, v):
        self.time, self.open, self.high, self.low, self.close, self.volume = t, o, h, l, c, v or 0


def fetch(prov, sym):
    js = prov._get(f"{prov.BASE}{sym}?range=59d&interval=5m&includePrePost=true", ttl=3600)
    r = js["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    out = []
    for i, ts in enumerate(r.get("timestamp") or []):
        o, h, l, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
        if None in (o, h, l, c) or min(o, h, l, c) <= 0:
            continue
        out.append(B(datetime.fromtimestamp(ts, timezone.utc), o, h, l, c, v))
    return out


def split(bars):
    pre, reg = defaultdict(list), defaultdict(list)
    for b in bars:
        t = b.time.astimezone(cal.ET)
        hm = (t.hour, t.minute)
        if (4, 0) <= hm < (9, 30):
            pre[t.date()].append(b)
        elif (9, 30) <= hm < (16, 0):
            reg[t.date()].append(b)
    return pre, reg


def all_setups(bars, pm_high):
    out = dict(signals(bars))
    if pm_high:
        for j in range(0, min(len(bars), 6)):
            if bars[j].high > pm_high and (j or bars[0].open <= pm_high):
                out["gapgo"] = (j, max(pm_high, bars[j].open), min(x.low for x in bars[:j + 1]))
                break
    return out


def candidates(data, idx, gap_min, rvol_min):
    """[(day, sym, setup, signal index, stop, bars)] honouring the live gates at the signal candle."""
    out = []
    for s, (pre, reg) in data.items():
        days = sorted(reg)
        for n, d in enumerate(days):
            bars = reg[d]
            if len(bars) < 70 or n < 5 or d not in idx:
                continue
            pc = reg[days[n - 1]][-1].close
            o = bars[0].open
            if not (5 <= o <= 100) or 100 * (o / pc - 1) < gap_min:
                continue
            prev = [reg[x][0].volume for x in days[max(0, n - 14):n] if reg[x]]
            if len(prev) < 5 or not mean(prev) or bars[0].volume / mean(prev) < rvol_min:
                continue
            pm_high = max((b.high for b in pre.get(d, [])), default=None)
            for setup, (i, lvl, stop) in all_setups(bars, pm_high).items():
                if i + 1 >= len(bars):
                    continue
                t = bars[i].time.astimezone(cal.ET)
                if (t + timedelta(minutes=5)).hour * 60 + (t + timedelta(minutes=5)).minute >= 11 * 60 + 30:
                    continue
                st = bars[i].time
                gate = True
                for ix in ("SPY", "QQQ"):
                    v = idx[d][ix].get(st)
                    if not v or v[0] <= v[1]:
                        gate = False
                q = idx[d]["QQQ"].get(st)
                if gate and q and 100 * (bars[i].close / o - 1) <= 100 * (q[0] / idx[d]["QQQ_open"] - 1):
                    gate = False
                if gate:
                    out.append(dict(d=d, sym=s, setup=setup, i=i, stop=stop, bars=bars, hour=t.hour,
                                    spy_up=idx[d]["SPY_up"]))
    return out


def run_trade(c, tgt_r, cost):
    bars, i, stop = c["bars"], c["i"], c["stop"]
    e = bars[i + 1].open * (1 + SLIP)                     # filled at the next candle's open, plus slippage
    if e <= stop:
        return None
    risk = (e - stop) / e
    if not (0.003 <= risk <= 0.06):
        return None
    tgt = e * (1 + tgt_r * risk)
    px = None
    for b in bars[i + 1:]:
        if b.low <= stop:
            px = min(stop, b.open)
            break
        if b.high >= tgt:
            px = max(tgt, b.open)
            break
        et = b.time.astimezone(cal.ET)
        if et.hour * 60 + et.minute >= 15 * 60 + 50:
            px = b.close
            break
    px = px or bars[-1].close
    ret = (px / e - 1) - cost / 100
    per = risk + cost / 100                                # risk per unit incl. costs
    return dict(R=ret / per, ret=100 * ret, fill_at=bars[i + 1].time, exit_ok=True)


def portfolio(cands, tgt_r, cost):
    rows = []
    by_day = defaultdict(list)
    for c in cands:
        by_day[c["d"]].append(c)
    eq = ACCOUNT
    for d in sorted(by_day):
        open_until, used = [], set()
        for c in sorted(by_day[d], key=lambda c: c["bars"][c["i"]].time):
            if c["sym"] in used:
                continue
            t0 = c["bars"][c["i"] + 1].time if c["i"] + 1 < len(c["bars"]) else None
            open_until = [u for u in open_until if u > t0]
            if t0 is None or len(open_until) >= 3:
                continue
            r = run_trade(c, tgt_r, cost)
            if not r:
                continue
            used.add(c["sym"])
            open_until.append(t0 + timedelta(hours=6))      # conservative: a slot is busy until the close
            pnl = r["R"] * RISK * eq
            eq += pnl
            rows.append(dict(c, **r, pnl=pnl))
    return rows


def describe(name, rows):
    if not rows:
        print("RESULT", name, "no trades", flush=True)
        return
    R = [r["R"] for r in rows]
    w, l = [x for x in R if x > 0], [x for x in R if x <= 0]
    pf = sum(w) / -sum(l) if l and sum(l) else float("inf")
    eq, peak, dd, streak, worst = 0.0, 0.0, 0.0, 0, 0
    for r in rows:
        eq += r["pnl"]
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
        streak = streak + 1 if r["R"] <= 0 else 0
        worst = max(worst, streak)
    random.seed(1)
    boots = sorted(mean(random.choices(R, k=len(R))) for _ in range(2000))
    ds = sorted({r["d"] for r in rows})
    mid = ds[len(ds) // 2]
    a = [r["R"] for r in rows if r["d"] < mid]
    b = [r["R"] for r in rows if r["d"] >= mid]
    print("RESULT", name, f"n={len(R)} win={100 * len(w) / len(R):.0f}% avg_win={mean(w) if w else 0:+.2f}R avg_loss={mean(l) if l else 0:+.2f}R",
          f"exp={mean(R):+.3f}R ({mean(r['pnl'] for r in rows):+.0f} ILS) PF={pf:.2f} maxDD={dd:,.0f} ILS max_losing_streak={worst}",
          f"CI95=[{boots[50]:+.3f}, {boots[1950]:+.3f}] halves {mean(a) if a else 0:+.3f}/{mean(b) if b else 0:+.3f}", flush=True)
    return R


def main():
    prov = YahooProvider()
    syms = sorted(set(SP500) | set(EXTRAS))
    got = pmap(lambda s: fetch(prov, s), syms + ["SPY", "QQQ"], workers=8)
    raw = {s: v for s, (ok, v) in got.items() if ok and v}
    idx = defaultdict(dict)
    for ix in ("SPY", "QQQ"):
        _, reg = split(raw.pop(ix, []))
        for d, bars in reg.items():
            vw = vwap(bars)
            idx[d][ix] = {b.time: (b.close, v) for b, v in zip(bars, vw)}
            idx[d][ix + "_open"] = bars[0].open
            if ix == "SPY":
                idx[d]["SPY_up"] = bars[-1].close > bars[0].open
    idx = {d: v for d, v in idx.items() if "SPY" in v and "QQQ" in v}
    data = {s: split(b) for s, b in raw.items()}
    print("RESULT stocks", len(data), "days", len(idx), flush=True)
    base = candidates(data, idx, 3, 2)
    print("RESULT signals passing all live gates", len(base), flush=True)
    for cost in (0.1, 0.25, 0.5):
        for st in ("orb5", "gapgo", "pullback", "vwap"):
            describe(f"cost {cost} {st:8s} 2R", portfolio([c for c in base if c["setup"] == st], 2, cost))
        describe(f"cost {cost} all four 2R", portfolio(base, 2, cost))
    rows = portfolio(base, 2, 0.25)
    for h in sorted({r["hour"] for r in rows}):
        describe(f"by hour {h}:00 ET", [r for r in rows if r["hour"] == h])
    describe("SPY up on the day", [r for r in rows if r["spy_up"]])
    describe("SPY down on the day", [r for r in rows if not r["spy_up"]])
    for g in (2, 3, 5):
        for rv in (1.5, 2, 3):
            cs = candidates(data, idx, g, rv) if (g, rv) != (3, 2) else base
            for tr in (1.5, 2, 3):
                rr = portfolio(cs, tr, 0.25)
                if rr:
                    R = [r["R"] for r in rr]
                    print("RESULT sens", f"gap>={g}% rvol>={rv} target {tr}R: n={len(R)} exp={mean(R):+.3f}R", flush=True)


if __name__ == "__main__":
    main()
