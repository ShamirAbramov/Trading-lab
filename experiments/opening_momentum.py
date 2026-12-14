"""Opening momentum on US "stocks in play" (owner 14.12 pasted a full guide: scanner + ORB / First Pullback /
VWAP Reclaim / Gap and Go, 0.5% account risk per trade, at least 1:2). This tests that guide as written.

Scanner (per day, known before or at the open, no look-ahead):
  price $5-100, gap from yesterday's close 3%+, pre-market volume 200k+ shares, relative volume of the first
  5-minute candle vs the same candle on the previous days (up to 14) 2x+. Keep the top 5 by relative volume.
  (News, spread and Level 2 are not in free history: the volume filters stand in for "something happened".)
Setups (long only, 5-minute candles, entries only on information up to that candle, price above VWAP at entry,
SPY above its own open at entry = "market strength"):
  orb5      break of the first 5-minute candle's high (first 2 hours); stop at that candle's low
  pullback  first push of 2%+ above the open in the first 30 min, a dip of 20-60% of the push that holds VWAP,
            then a break of the previous candle's high; stop at the dip low
  vwap      up 2%+ on the day, closes under VWAP, then closes back above: enter next candle; stop at the dip low
  gapgo     break of the pre-market high in the first 30 min; stop at the lowest low so far
  orb_paper the 2024 ORB study's rules: top 20 by relative volume, first candle green, break of its high,
            stop 10% of the 14-day ATR, no target, out at the close
Targets: 1:2, 1:3, +5%, +7.5%, +10%; stop first if both in one candle; else out at the 15:55 candle's close.
Stops nearer than 0.3% or farther than 6% are skipped. Costs per round trip (spread + slippage + commission):
0.15%, 0.25%, 0.5%. Results in R (1R = the planned loss; at 0.5% account risk, +1R = +0.5% of the account).
Honest: ranked on the first half of the days, judged on the second. Yahoo keeps ~60 days of 5-minute bars, so this
is a short sample. Read-only research.
"""
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.market_universe import fetch_directory, liquidity_screen  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

ET = ZoneInfo("America/New_York")
TARGETS = ("2R", "3R", 5.0, 7.5, 10.0)
SETUPS = ("orb5", "pullback", "vwap", "gapgo")
COSTS = (0.15, 0.25, 0.5)


class B:
    __slots__ = ("t", "open", "high", "low", "close", "volume")

    def __init__(self, t, o, h, l, c, v):
        self.t, self.open, self.high, self.low, self.close, self.volume = t, o, h, l, c, v or 0


def bars_prepost(prov, sym):
    js = prov._get(f"{prov.BASE}{sym.upper()}?range=59d&interval=5m&includePrePost=true", ttl=3600)
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    out = []
    for i, ts in enumerate(res.get("timestamp") or []):
        o, h, l, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
        if None in (o, h, l, c) or min(o, h, l, c) <= 0:
            continue
        out.append(B(datetime.fromtimestamp(ts, timezone.utc).astimezone(ET), o, h, l, c, v))
    return out


def by_day(bars):
    pre, reg = defaultdict(list), defaultdict(list)
    for b in bars:
        hm = (b.t.hour, b.t.minute)
        if (4, 0) <= hm < (9, 30):
            pre[b.t.date()].append(b)
        elif (9, 30) <= hm < (16, 0):
            reg[b.t.date()].append(b)
    return pre, reg


def vwap(bars):
    pv = v = 0.0
    out = []
    for b in bars:
        tp = (b.high + b.low + b.close) / 3
        pv += tp * b.volume
        v += b.volume
        out.append(pv / v if v else tp)
    return out


def signals(bars, pm_high, spy_open, spy_px):
    """{setup: (i, entry, stop)}; spy_px(i) is SPY's close at candle i (None if unknown)."""
    vw = vwap(bars)
    o = bars[0].open
    ok = lambda i, e: e > vw[max(0, i - 1)] and (spy_px(i) is None or spy_px(i) > spy_open)  # noqa: E731
    out = {}
    hi, lo = bars[0].high, bars[0].low
    for j in range(1, min(len(bars), 25)):
        if bars[j].high > hi:
            e = max(hi, bars[j].open)
            if ok(j, e):
                out["orb5"] = (j, e, lo)
            break
    push_hi, push_j = None, None
    for j in range(min(len(bars), 6)):
        if bars[j].high >= o * 1.02 and (push_hi is None or bars[j].high > push_hi):
            push_hi, push_j = bars[j].high, j
    if push_hi:
        move, dip = push_hi - o, None
        for j in range(push_j + 1, min(len(bars), 18)):
            b = bars[j]
            if b.high > push_hi and dip is None:
                push_hi, push_j, move = b.high, j, b.high - o
                continue
            dip = b.low if dip is None else min(dip, b.low)
            depth = (push_hi - dip) / move if move else 0
            if depth > 0.6 or b.close < vw[j]:
                break
            if j + 1 < len(bars) and depth >= 0.2 and bars[j + 1].high > b.high:
                e = max(b.high, bars[j + 1].open)
                if ok(j + 1, e):
                    out["pullback"] = (j + 1, e, dip)
                break
    dipped, dip_low = False, None
    for j in range(3, len(bars) - 1):
        b = bars[j]
        if b.close < vw[j] and b.close > o:
            dipped, dip_low = True, min(dip_low or b.low, b.low)
        elif dipped and b.close > vw[j] and b.close >= o * 1.02:
            e = bars[j + 1].open
            if ok(j + 1, e):
                out["vwap"] = (j + 1, e, dip_low)
            break
        if dipped:
            dip_low = min(dip_low, b.low)
    if pm_high:
        for j in range(0, min(len(bars), 6)):
            if bars[j].high > pm_high and (j or bars[0].open <= pm_high):
                e = max(pm_high, bars[j].open)
                if ok(j, e):
                    out["gapgo"] = (j, e, min(x.low for x in bars[:j + 1]) if j else bars[0].low)
                break
    return out


def run_trade(bars, i, e, stop, tgt):
    for k, b in enumerate(bars[i:]):
        if b.low <= stop:
            return 100 * (min(stop, b.open) / e - 1), "stop"
        if tgt and b.high >= tgt:
            return 100 * (max(tgt, b.open if k else tgt) / e - 1), "target"
    return 100 * (bars[-1].close / e - 1), "close"


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    syms = sorted(fetch_directory(http))
    keep = liquidity_screen(prov, syms, end, min_price=5.0, min_dollar_vol=5e6, log=lambda m: print("RESULT", m, flush=True))
    dl = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.daily(s, end - timedelta(days=150), end + timedelta(days=1)),
                                                 sorted(keep), workers=8).items() if ok and ser.bars}
    cand = set()
    for s, bs in dl.items():
        for a, b in zip(bs, bs[1:]):
            if b.time.date() >= end - timedelta(days=58) and a.close and b.open / a.close - 1 >= 0.03 and 5 <= b.open <= 100:
                cand.add(s)
    print("RESULT US liquid", len(keep), "with a 3%+ gap day at $5-100 in 58 days", len(cand), flush=True)
    got = pmap(lambda s: bars_prepost(prov, s), sorted(cand | {"SPY"}), workers=8)
    errs = [repr(v)[:120] for ok, v in got.values() if not ok]
    if errs:
        print("RESULT fetch errors", len(errs), errs[:3], flush=True)
    raw = {s: v for s, (ok, v) in got.items() if ok and v}
    spy_pre, spy_reg = by_day(raw.pop("SPY", []))
    print("RESULT intraday series", len(raw), "SPY days", len(spy_reg), flush=True)
    # scanner
    day_c = defaultdict(list)
    for s, bars in raw.items():
        pre, reg = by_day(bars)
        dd = {b.time.date(): b for b in dl.get(s, [])}
        dk = sorted(dd)
        regdays = sorted(reg)
        for n, d in enumerate(regdays):
            rb = reg[d]
            if len(rb) < 70 or d not in dd or dk.index(d) < 15:
                continue
            k = dk.index(d)
            pc = dd[dk[k - 1]].close
            gap = 100 * (rb[0].open / pc - 1)
            if gap < 3 or not (5 <= rb[0].open <= 100):
                continue
            pm_vol = sum(b.volume for b in pre.get(d, []))
            prev5 = [reg[x][0].volume for x in regdays[max(0, n - 14):n] if reg[x]]
            if len(prev5) < 5 or not mean(prev5):
                continue
            rvol = rb[0].volume / mean(prev5)
            hist = [dd[x] for x in dk[k - 14:k]]
            atr = mean(max(h.high, p.close) - min(h.low, p.close) for p, h in zip([dd[dk[k - 15]]] + hist[:-1], hist))
            pm_high = max((b.high for b in pre.get(d, [])), default=None)
            day_c[d].append(dict(sym=s, bars=rb, gap=gap, pm_vol=pm_vol, rvol=rvol, atr=atr, pm_high=pm_high))
    days = sorted(day_c)
    if not days:
        print("RESULT no days", flush=True)
        return
    half = days[len(days) // 2]
    rows, paper = [], []
    n_scan = []
    for d in days:
        sp = spy_reg.get(d) or []
        spy_open = sp[0].open if sp else None
        spy_at = {b.t: b.close for b in sp}
        allc = sorted(day_c[d], key=lambda c: -c["rvol"])
        # 2024 ORB study: top 20 by relative volume (RVOL >= 1), no other filter
        for c in [c for c in allc if c["rvol"] >= 1][:20]:
            b0 = c["bars"][0]
            if b0.close <= b0.open:
                continue
            for j in range(1, len(c["bars"])):
                if c["bars"][j].high > b0.high:
                    e = max(b0.high, c["bars"][j].open)
                    stop = e - 0.1 * c["atr"]
                    r, how = run_trade(c["bars"], j, e, stop, None)
                    paper.append(dict(day=d, r=r, risk=100 * (1 - stop / e), how=how))
                    break
        picks = [c for c in allc if c["pm_vol"] >= 200_000 and c["rvol"] >= 2][:5]
        n_scan.append(len(picks))
        for c in picks:
            bars = c["bars"]
            spx = lambda i, bars=bars: spy_at.get(bars[i].t) if spy_open else None  # noqa: E731
            for setup, (i, e, stop) in signals(bars, c["pm_high"], spy_open or 0, spx).items():
                risk = 100 * (1 - stop / e)
                if not (0.3 <= risk <= 6):
                    continue
                for tg in TARGETS:
                    tp = e * (1 + (int(tg[0]) * risk / 100 if isinstance(tg, str) else tg / 100))
                    r, how = run_trade(bars, i, e, stop, tp)
                    rows.append(dict(day=d, sym=c["sym"], setup=setup, tg=tg, r=r, risk=risk, how=how))
    print("RESULT days", len(days), "scanner picks per day avg", round(mean(n_scan), 1), "days with none",
          sum(1 for x in n_scan if not x), "signals", len(rows) // len(TARGETS), flush=True)
    for cost in COSTS:
        agg = defaultdict(lambda: {"a": [], "b": [], "pa": [], "pb": [], "hit": 0, "stop": 0, "win": 0})
        for r in rows:
            g = agg[(r["setup"], r["tg"])]
            R = (r["r"] - cost) / r["risk"]
            h = "a" if r["day"] < half else "b"
            g[h].append(R)
            g["p" + h].append(r["r"] - cost)
            g["hit"] += r["how"] == "target"
            g["stop"] += r["how"] == "stop"
            g["win"] += r["r"] - cost > 0
        ranked = sorted(agg, key=lambda k: -sum(agg[k]["a"]))
        for k in ranked:
            g = agg[k]
            n = len(g["a"]) + len(g["b"])
            allR = g["a"] + g["b"]
            print("RESULT cost", cost, f"{k[0]:8s} target {k[1]!s:4s}", f"n={n} win={100 * g['win'] / n:.0f}%",
                  f"target_hit={100 * g['hit'] / n:.0f}% stopped={100 * g['stop'] / n:.0f}%",
                  f"avgR={mean(allR):+.2f} avg%={mean(g['pa'] + g['pb']):+.2f}",
                  f"| first avgR={mean(g['a']) if g['a'] else 0:+.2f} | second avgR={mean(g['b']) if g['b'] else 0:+.2f} n2={len(g['b'])}",
                  f"| account at 0.5% risk: {0.5 * sum(allR):+.1f}%", flush=True)
        best = ranked[0]
        print("RESULT cost", cost, "picked on first half:", best, "second-half avgR",
              round(mean(agg[best]["b"]) if agg[best]["b"] else 0, 2), "n2", len(agg[best]["b"]), flush=True)
        if paper:
            Ra = [(p["r"] - cost) / p["risk"] for p in paper if p["day"] < half]
            Rb = [(p["r"] - cost) / p["risk"] for p in paper if p["day"] >= half]
            print("RESULT cost", cost, "orb_paper", f"n={len(paper)} win={100 * mean(p['r'] - cost > 0 for p in paper):.0f}%",
                  f"avg_stop%={mean(p['risk'] for p in paper):.2f} avgR={mean(Ra + Rb):+.2f} first={mean(Ra) if Ra else 0:+.2f}",
                  f"second={mean(Rb) if Rb else 0:+.2f} avg%={mean(p['r'] - cost for p in paper):+.2f}", flush=True)


if __name__ == "__main__":
    main()
