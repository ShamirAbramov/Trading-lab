"""Grow a winning trade (owner 14.12: "ברגע שיש הצלחה שידע להגדיל אותה"), whole Tel Aviv list + S&P 500 & liquid US.

Entry: the close breaks the highest high of the last N days, above its 200-day average, liquid; buy at the next open.
"pyramid": a third of the unit at entry, stop k x ATR below; add a third at +a ATR and the last third at +2a ATR
           (at that price, or the open if it gaps above); after the 2nd third the stop goes to the entry, after the
           3rd to entry + a ATR; always trail at the highest high - t ATR.
"full":    the whole unit at entry, same stop and trail (to see what growing the trade adds).
Same day stop and add: the stop counts first (pessimistic). Gap below the stop: out at the open. Max 120 days.
Portfolio: at most 10 trades at once, 10% of the account each (full unit), marked to market daily.
Costs per round trip on each third: Tel Aviv 0.3% / 0.4%, US 0.1% / 0.2%. Honest choice: each year's setting is
picked on the years before it. Survivorship: today's lists (US trades before a stock joined the S&P 500 are dropped).
Read-only research, paper only.
"""
import itertools
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_universe import tickers  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402

YEARS = 9
SLOTS, W = 10, 0.10


def load(prov, syms, end):
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=365 * YEARS + 30), end + timedelta(days=1)), syms, workers=8)
    out = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 300:
            bs = [b for b in ser.bars if b.close and b.high and b.low and b.open]
            out[s] = bs
    return out


_SIG = {}


def signals(key, bs, N, min_turn):
    """Indices i where the close breaks the N-day high, above the 200-day average, liquid (cached)."""
    ck = (key, N)
    if ck in _SIG:
        return _SIG[ck]
    out = []
    closes = [x.close for x in bs]
    run = sum(closes[:200])
    for i in range(200, len(bs) - 2):
        sma = run / 200
        run += closes[i] - closes[i - 200]
        b = bs[i]
        if b.close <= sma or b.close <= max(x.high for x in bs[i - N:i]):
            continue
        if median(x.close * x.volume for x in bs[i - 20:i]) < min_turn:
            continue
        out.append(i)
    _SIG[ck] = out
    return out


def trades_for(key, bs, N, k, a, t, mode, cost, min_turn, start_ok=None):
    """All trades of one stock. Each: entry day, list of (day, value in full units incl. costs), result %."""
    out = []
    n = len(bs)
    free_from = 0
    for i in signals(key, bs, N, min_turn):
        if i < free_from or (start_ok and not start_ok(bs[i].time.date())):
            continue
        trs = [max(x.high, y.close) - min(x.low, y.close) for x, y in zip(bs[i - 13:i + 1], bs[i - 14:i])]
        atr = sum(trs) / len(trs)
        e = bs[i + 1].open
        if not e or atr <= 0:
            continue
        third = 1 / 3 if mode == "pyramid" else 1.0
        fills = [(e, third if mode == "pyramid" else 1.0)]
        stop = e - k * atr
        hi = e
        path = []
        j = i + 1
        exit_px = None
        while j < n and j <= i + 120:
            x = bs[j]
            if j > i + 1 or True:
                if x.open <= stop and j > i + 1:
                    exit_px = x.open
                elif x.low <= stop:
                    exit_px = stop
            if exit_px is None and mode == "pyramid":
                for lvl_n, lvl in ((1, e + a * atr), (2, e + 2 * a * atr)):
                    if len(fills) == lvl_n and x.high >= lvl:
                        fills.append((max(lvl, x.open), third))
                        stop = max(stop, e if lvl_n == 1 else e + a * atr)
            px = exit_px if exit_px is not None else x.close
            val = sum(sz * (px / f - 1) for f, sz in fills) - cost / 100 * sum(sz for _, sz in fills) * (1 if exit_px is not None else 0.5)
            path.append((x.time.date(), val))
            if exit_px is not None:
                break
            hi = max(hi, x.high)
            stop = max(stop, hi - t * atr)
            j += 1
        if exit_px is None and path:                       # time limit: out at the last close
            f_val = sum(sz * (bs[j - 1].close / f - 1) for f, sz in fills) - cost / 100 * sum(sz for _, sz in fills)
            path[-1] = (path[-1][0], f_val)
        if path:
            out.append(dict(day=bs[i].time.date(), path=path, res=100 * path[-1][1], adds=len(fills)))
        free_from = j + 1
    return out


def portfolio(all_trades, years=None):
    """10 slots, 10% each, first come first served by signal day. Daily portfolio returns."""
    evs = sorted(all_trades, key=lambda x: x["day"])
    busy_until = []
    daily = defaultdict(float)
    taken = []
    for tr in evs:
        d0 = tr["day"]
        busy_until = [u for u in busy_until if u >= d0]
        if len(busy_until) >= SLOTS:
            continue
        busy_until.append(tr["path"][-1][0])
        prev = 0.0
        for d, v in tr["path"]:
            daily[d] += W * (v - prev)
            prev = v
        taken.append(tr)
    return dict(daily), taken


def curve(daily, years=None):
    ds = sorted(d for d in daily if years is None or d.year in years)
    eq, peak, dd = 1.0, 1.0, 0.0
    for d in ds:
        eq *= 1 + daily[d]
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    yrs = max(len(ds) / 250, 0.1)
    return 100 * (eq ** (1 / yrs) - 1), 100 * dd, 100 * (eq - 1)


def describe(taken):
    rs = [t["res"] for t in taken]
    if not rs:
        return "no trades"
    w = [r for r in rs if r > 0]
    l = [r for r in rs if r <= 0]
    big = sum(1 for r in rs if r <= -5)
    return (f"trades={len(rs)} win={100 * len(w) / len(rs):.0f}% avg_win={sum(w) / max(1, len(w)):+.2f}% "
            f"avg_loss={sum(l) / max(1, len(l)):+.2f}% worst={min(rs):+.1f}% losses_over_5%={100 * big / len(rs):.0f}% "
            f"best={max(rs):+.1f}%")


def run_market(name, D, costs, min_turn, start_ok=None):
    years = sorted({b.time.year for bs in D.values() for b in bs})
    grid = list(itertools.product((20, 55), (1.0, 1.5), (1.0, 2.0), (2.0, 3.0)))
    for cost in costs:
        fam = {}
        for mode in ("pyramid", "full"):
            for N, k, a, t in grid:
                trs = []
                for s, bs in D.items():
                    trs += trades_for((name, s), bs, N, k, a, t, mode, cost, min_turn, start_ok(s) if start_ok else None)
                daily, taken = portfolio(trs)
                fam[(mode, N, k, a, t)] = (daily, taken)
                c, dd, _ = curve(daily)
                print("RESULT", name, "cost", cost, mode, f"N={N} k={k} a={a} t={t}", f"CAGR={c:+.1f}% maxDD={dd:.1f}%",
                      describe(taken), flush=True)
        for mode in ("pyramid", "full", "any"):
            keys = [k_ for k_ in fam if mode == "any" or k_[0] == mode]
            oos, picks, oos_tr = {}, [], []
            for y in years[3:]:
                past = {v for v in years if v < y}
                best = max(keys, key=lambda kk: (lambda c: c[0] / max(2.0, -c[1]))(curve(fam[kk][0], past)))
                picks.append((y, best))
                for d, r in fam[best][0].items():
                    if d.year == y:
                        oos[d] = r
                oos_tr += [tr for tr in fam[best][1] if tr["day"].year == y]
            c, dd, _ = curve(oos)
            yr = {y: round(curve(oos, {y})[2], 1) for y in years[3:]}
            print("RESULT", name, "walk-forward", mode, "cost", cost, f"OOS CAGR={c:+.1f}% maxDD={dd:.1f}%", yr,
                  describe(oos_tr), picks, flush=True)


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    ta = load(prov, [s + ".TA" for s in tickers(http)], end)
    print("RESULT tase stocks", len(ta), flush=True)
    run_market("TASE", ta, (0.3, 0.4), 1e8)
    us_syms = sorted(set(SP500) | set(EXTRAS))
    us = load(prov, us_syms, end)
    print("RESULT us stocks", len(us), flush=True)
    start_ok = None
    try:
        from tradinglab.data.sp500_history import date_added
        added = date_added(http)
        start_ok = lambda s: (lambda d: d >= added[s]) if s in added else None   # noqa: E731
        print("RESULT s&p join dates", len(added), flush=True)
    except Exception as e:
        print("RESULT no join dates", type(e).__name__, flush=True)
    run_market("US", us, (0.1, 0.2), 2e7, start_ok)


if __name__ == "__main__":
    main()
