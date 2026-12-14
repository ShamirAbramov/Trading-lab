"""Multi-day trend trades (owner 14.12: "עסקאות של כמה ימים"), over as many years as free data has.

US: S&P 500 members + liquid extras, daily since 1995 where Yahoo has it (trades before a stock joined the S&P 500 are
dropped, which cuts most of the survivorship bias). Tel Aviv: TA-35/TA-125 members, as far back as Yahoo goes.
Setups (long only, buy at the next open after the signal, stop checked on daily lows):
  breakout55   close above the 55-day high and the 200-day average; out when the close drops under the 50-day average
  breakout20   20-day high above the 200-day average; out under the 20-day average
  golden       50-day average crosses above the 200-day; out when it crosses back
  pullback     above the 200-day average and 2-day RSI under 10 (a dip in an uptrend); out on a close above the 5-day
               average or after 10 days
  high52       new 52-week high; out under the 50-day average
  trend_ema    close crosses above the 20-day EMA while 20 > 50 > 200 EMA; out under the 50-day EMA
Every setup also has a protective stop of 3x ATR(14) under the entry. Portfolio: at most 10 trades, 10% each, marked to
market daily. Costs per round trip: US 0.1%, Tel Aviv 0.3%. Honest: each year's setup is picked on the years before.
Benchmarks: SPY and the TA-125 index, bought and held. Read-only research.
"""
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402

SETUPS = ("breakout55", "breakout20", "golden", "pullback", "high52", "trend_ema")
SLOTS, W = 10, 0.10


def sma(xs, n):
    out, s = [None] * len(xs), 0.0
    for i, x in enumerate(xs):
        s += x
        if i >= n:
            s -= xs[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def ema(xs, n):
    out, a, e = [], 2 / (n + 1), None
    for x in xs:
        e = x if e is None else e + a * (x - e)
        out.append(e)
    return out


def rsi2(xs):
    out = [None] * len(xs)
    up = dn = None
    for i in range(1, len(xs)):
        d = xs[i] - xs[i - 1]
        u, w = max(d, 0), max(-d, 0)
        up = u if up is None else (up + u) / 2
        dn = w if dn is None else (dn + w) / 2
        out[i] = 100 if dn == 0 else 100 - 100 / (1 + up / dn)
    return out


def trades(bs, setup, cost, ok_day=None):
    c = [b.close for b in bs]
    n = len(bs)
    if n < 260:
        return []
    s5, s20, s50, s200 = sma(c, 5), sma(c, 20), sma(c, 50), sma(c, 200)
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    r2 = rsi2(c)
    tr = [0.0] + [max(bs[i].high, c[i - 1]) - min(bs[i].low, c[i - 1]) for i in range(1, n)]
    atr = sma(tr, 14)
    out, i = [], 252
    while i < n - 2:
        sig = False
        if s200[i] and c[i] > 0:
            if setup == "breakout55":
                sig = c[i] > max(b.high for b in bs[i - 55:i]) and c[i] > s200[i]
            elif setup == "breakout20":
                sig = c[i] > max(b.high for b in bs[i - 20:i]) and c[i] > s200[i]
            elif setup == "golden":
                sig = s50[i] > s200[i] and s50[i - 1] <= s200[i - 1]
            elif setup == "pullback":
                sig = c[i] > s200[i] and r2[i] is not None and r2[i] < 10
            elif setup == "high52":
                sig = c[i] >= max(b.high for b in bs[i - 252:i])
            elif setup == "trend_ema":
                sig = c[i] > e20[i] and c[i - 1] <= e20[i - 1] and e20[i] > e50[i] > e200[i]
        if not sig or (ok_day and not ok_day(bs[i].time.date())) or not atr[i]:
            i += 1
            continue
        e = bs[i + 1].open
        if not e:
            i += 1
            continue
        stop = e - 3 * atr[i]
        path, j, px = [], i + 1, None
        while j < n:
            b = bs[j]
            if b.low <= stop:
                px = min(stop, b.open)
            else:
                ex = ((setup == "breakout55" and c[j] < s50[j]) or (setup == "breakout20" and c[j] < s20[j]) or
                      (setup == "golden" and s50[j] < s200[j]) or (setup == "high52" and c[j] < s50[j]) or
                      (setup == "trend_ema" and c[j] < e50[j]) or
                      (setup == "pullback" and (c[j] > s5[j] or j - i >= 10)))
                if ex and j + 1 < n:
                    path.append((b.time.date(), c[j] / e - 1))
                    j += 1
                    px = bs[j].open
            if px is not None:
                path.append((bs[j].time.date(), px / e - 1 - cost / 100))
                break
            path.append((b.time.date(), c[j] / e - 1))
            j += 1
        if path:
            out.append(dict(day=bs[i].time.date(), path=path, res=100 * path[-1][1]))
        i = j + 1
    return out


def portfolio(trs):
    busy, daily, taken = [], defaultdict(float), []
    for t in sorted(trs, key=lambda x: x["day"]):
        busy = [u for u in busy if u >= t["day"]]
        if len(busy) >= SLOTS:
            continue
        busy.append(t["path"][-1][0])
        prev = 0.0
        for d, v in t["path"]:
            daily[d] += W * (v - prev)
            prev = v
        taken.append(t)
    return dict(daily), taken


def curve(daily, years=None):
    ds = sorted(d for d in daily if years is None or d.year in years)
    eq, peak, dd = 1.0, 1.0, 0.0
    for d in ds:
        eq *= max(0.0, 1 + daily[d])
        if eq <= 0:
            return -100.0, -100.0, -100.0
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    yrs = max(len(ds) / 252, 0.1)
    return 100 * (eq ** (1 / yrs) - 1), 100 * dd, 100 * (eq - 1)


def describe(taken):
    rs = [t["res"] for t in taken]
    if not rs:
        return "no trades"
    w = [r for r in rs if r > 0]
    l = [r for r in rs if r <= 0]
    return (f"trades={len(rs)} win={100 * len(w) / len(rs):.0f}% avg_win={sum(w) / max(1, len(w)):+.1f}% "
            f"avg_loss={sum(l) / max(1, len(l)):+.1f}% share_5_10={100 * sum(1 for r in rs if r >= 5) / len(rs):.0f}%")


def run(name, D, cost, ok=None, bench=None):
    years = sorted({b.time.year for bs in D.values() for b in bs})
    print("RESULT", name, "stocks", len(D), "years", years[0], "-", years[-1], flush=True)
    if bench:
        c, dd, _ = curve(bench)
        print("RESULT", name, "benchmark buy and hold", f"CAGR={c:+.1f}% maxDD={dd:.1f}%", flush=True)
    fam = {}
    for st in SETUPS:
        trs = []
        for s, bs in D.items():
            trs += trades(bs, st, cost, ok(s) if ok else None)
        fam[st] = portfolio(trs)
        c, dd, _ = curve(fam[st][0])
        print("RESULT", name, st, f"CAGR={c:+.1f}% maxDD={dd:.1f}%", describe(fam[st][1]), flush=True)
    oos, picks, otr = {}, [], []
    for y in years[5:]:
        past = {v for v in years if v < y}
        best = max(SETUPS, key=lambda k: (lambda c: c[0] / max(5.0, -c[1]))(curve(fam[k][0], past)))
        picks.append((y, best))
        for d, r in fam[best][0].items():
            if d.year == y:
                oos[d] = r
        otr += [t for t in fam[best][1] if t["day"].year == y]
    c, dd, _ = curve(oos)
    yr = {y: round(curve(oos, {y})[2], 1) for y in years[5:]}
    print("RESULT", name, "walk-forward", f"OOS CAGR={c:+.1f}% maxDD={dd:.1f}%", describe(otr), flush=True)
    print("RESULT", name, "walk-forward years", yr, flush=True)
    print("RESULT", name, "walk-forward picks", picks, flush=True)
    if bench:
        b_oos = {d: r for d, r in bench.items() if d.year >= years[5]}
        c, dd, _ = curve(b_oos)
        print("RESULT", name, "benchmark same years", f"CAGR={c:+.1f}% maxDD={dd:.1f}%", flush=True)


def clean(bars, jump=0.45):
    """Yahoo's Tel Aviv history has unit switches (agorot/shekels) and bad prints that look like +600% days. Keep the
    longest stretch with no daily close move above 45% and no zero prices."""
    best, cur = [], []
    for b in bars:
        if not (b.close and b.open and b.low and b.high) or (cur and abs(b.close / cur[-1].close - 1) > jump):
            best = max(best, cur, key=len)
            cur = [b] if b.close and b.open and b.low and b.high else []
        else:
            cur.append(b)
    return max(best, cur, key=len)


def daily_rets(bars):
    return {b.time.date(): b.close / a.close - 1 for a, b in zip(bars, bars[1:]) if a.close}


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    start = date(1995, 1, 1)
    from experiments.tase_universe import tickers
    ta = [s + ".TA" for s in tickers(http)]
    D = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.daily(s, start, end), ta, workers=6).items() if ok and ser.bars}
    D = {s: c for s, c in ((s, clean(bs)) for s, bs in D.items()) if len(c) > 300}
    try:
        bench = daily_rets(prov.daily("^TA125.TA", start, end).bars)
    except Exception:
        bench = None
    run("TASE", D, 0.3, None, bench)
    us = sorted(set(SP500) | set(EXTRAS))
    D = {s: ser.bars for s, (ok, ser) in pmap(lambda s: prov.daily(s, start, end), us, workers=8).items() if ok and ser.bars}
    D = {s: c for s, c in ((s, clean(bs)) for s, bs in D.items()) if len(c) > 300}
    ok = None
    try:
        from tradinglab.data.sp500_history import date_added
        added = date_added(http)
        ok = lambda s: (lambda d: d >= added[s]) if s in added else None   # noqa: E731
    except Exception as e:
        print("RESULT no S&P join dates", type(e).__name__, flush=True)
    run("US", D, 0.1, ok, daily_rets(prov.daily("SPY", start, end).bars))


if __name__ == "__main__":
    main()
