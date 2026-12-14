"""Tel Aviv robot: tune every parameter honestly (owner 14.12 "תשפר את כל הפרמטרים").

~5 years of daily bars, the live signal (gap between the New York implied price and the Tel Aviv open), exit at the
New York price else the close, 0.2% round-trip cost. A protective stop is priced pessimistically on daily bars: if the
day's low (high for a short) went through it, the trade lost the stop, even if the target was also reached.
Every year the best setting is chosen on the years BEFORE it only, then used on that year: that is the out-of-sample
result, compared with today's live setting on the same years. Read-only research.
"""
import itertools
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.2
LIVE = dict(min_gap=1.0, max_gap=6.0, window=20, cutoff=0.0, stop=2.0)
GRID = dict(min_gap=[0.75, 1.0, 1.25, 1.5], max_gap=[4.0, 5.0, 6.0, 8.0], window=[10, 20, 40],
            cutoff=[-0.1, 0.0, 0.1], stop=[None, 1.5, 2.0, 3.0])


def signals(D):
    FX = D.get("ILS=X") or []
    out = []
    for us, ta in ml_tase.PAIRS.items():
        U, T = D.get(us) or [], D.get(ta) or []
        if not U or not T or not FX:
            continue
        hist = []                                   # this stock's earlier results (gap < 6, the live record)
        for i in range(40, len(T)):
            b = T[i]
            if not b.open or not b.close:
                continue
            f = ml_tase.feature_row(U, T[:i], FX, b.time.date(), b.open, 0.5)
            if not f or f["turnover"] < ml_tase.MIN_TURNOVER_ILS or not (0.75 <= abs(f["diff"]) < 15):
                continue
            s = 1 if f["long"] else -1
            o, imp = b.open, f["implied_raw"]
            hit = b.high >= imp if s > 0 else b.low <= imp
            tp = s * 100 * ((imp if hit else b.close) / o - 1)
            c = [x.close for x in T[i - 21:i] if x.close]
            rets = [100 * (c[k] / c[k - 1] - 1) for k in range(1, len(c))]
            r = dict(day=b.time.date().isoformat(), sym=us, long=f["long"], gap=abs(f["diff"]), tp=tp,
                     adverse=-s * 100 * ((b.low if s > 0 else b.high) / o - 1), vol=pstdev(rets) if len(rets) >= 10 else 2.5,
                     hist=list(hist))
            out.append(r)
            if abs(f["diff"]) < 6:
                hist.append(tp - COST)
    out.sort(key=lambda r: (r["day"], r["sym"]))
    return out


def stop_of(r, k):
    return None if k is None else min(8.0, max(2.0, k * r["vol"]))


def result(r, c):
    st = stop_of(r, c["stop"])
    if st is not None and r["adverse"] >= st:
        return -st - COST
    return r["tp"] - COST


def keep(r, c):
    if c.get("side") == "long" and not r["long"]:
        return False
    if not (c["min_gap"] <= r["gap"] < c["max_gap"]):
        return False
    h = r["hist"][-c["window"]:]
    return not (len(r["hist"]) >= 20 and mean(h) < c["cutoff"])


def stats(rows, c):
    xs = [result(r, c) for r in rows if keep(r, c)]
    return len(xs), (mean(xs) if xs else 0.0), sum(xs)


def equity(rows, c, max_stock, risk):
    """Whole account split over the day's trades, at most max_stock per stock, loss at the stop <= risk of the account."""
    by = defaultdict(list)
    for r in rows:
        if keep(r, c):
            by[r["day"]].append(r)
    eq, peak, dd, curve = 1.0, 1.0, 0.0, {}
    for d in sorted(by):
        ts = by[d]
        day = 0.0
        for r in ts:
            w = min(1.0 / len(ts), max_stock)
            st = stop_of(r, c["stop"])
            if risk and st:
                w = min(w, risk / (st / 100))
            day += w * result(r, c) / 100
        eq *= 1 + day
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
        curve[d] = eq
    return eq, dd, curve


def cagr(eq, days):
    yrs = max(days / 365.25, 0.1)
    return 100 * (eq ** (1 / yrs) - 1)


def robust(rows, years):
    """Costs 0.2 / 0.3 / 0.4% and buys only (shorts may not be available in Tel Aviv), per year, and the gap choice
    re-made walk-forward at each cost."""
    global COST
    tuned = dict(LIVE, min_gap=0.75, max_gap=4.0, stop=3.0)
    for cost in (0.2, 0.3, 0.4):
        COST = cost
        for name, c in (("live", LIVE), ("tuned", tuned), ("tuned_long", dict(tuned, side="long")),
                        ("live_long", dict(LIVE, side="long"))):
            per = {y: (lambda st: (st[0], round(st[1], 3), round(st[2], 1)))(stats([r for r in rows if r["day"][:4] == y], c))
                   for y in years[2:]}
            n, a, t = stats([r for r in rows if r["day"][:4] >= years[2]], c)
            print("RESULT robust cost", cost, name, f"2023+: n={n} avg={a:+.3f} sum={t:+.1f}", per, flush=True)
        for side in ("both", "long"):
            tot = 0.0
            picks = []
            for y in years[2:]:
                past = [r for r in rows if r["day"][:4] < y]
                cur = [r for r in rows if r["day"][:4] == y]
                g = max(((a, b) for a in GRID["min_gap"] for b in GRID["max_gap"]),
                        key=lambda ab: stats(past, dict(tuned, min_gap=ab[0], max_gap=ab[1], side=side))[2])
                picks.append(g)
                tot += stats(cur, dict(tuned, min_gap=g[0], max_gap=g[1], side=side))[2]
            print("RESULT robust walk-forward gaps cost", cost, side, picks, "OOS sum", round(tot, 1), flush=True)
        for ms, rk in ((0.5, 0.02), (0.5, 0.03)):
            for side in ("both", "long"):
                eq, dd, _ = equity(rows, dict(tuned, side=side), ms, rk)
                span = (datetime.fromisoformat(rows[-1]["day"]) - datetime.fromisoformat(rows[0]["day"])).days
                print("RESULT robust sizing cost", cost, side, ms, rk, f"CAGR={cagr(eq, span):+.1f}% maxDD={100 * dd:.1f}%", flush=True)
    COST = 0.2


def main():
    now = datetime.now(timezone.utc)
    rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), now.date()))
    years = sorted({r["day"][:4] for r in rows})
    if "--robust" in sys.argv:
        robust(rows, years)
        return
    print("RESULT signals", len(rows), rows[0]["day"], rows[-1]["day"], years, flush=True)
    n, a, t = stats(rows, LIVE)
    print("RESULT live setting all years", f"n={n} avg={a:+.3f}% sum={t:+.1f}%", flush=True)
    # one change at a time around the live setting (full data: only to see how smooth it is)
    for k, vals in GRID.items():
        line = []
        for v in vals:
            n, a, t = stats(rows, dict(LIVE, **{k: v}))
            line.append(f"{v}: n={n} avg={a:+.3f} sum={t:+.0f}")
        print("RESULT one-at-a-time", k, " | ".join(line), flush=True)
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    tot_live, tot_pick = [], []
    for y in years[2:]:
        past = [r for r in rows if r["day"][:4] < y]
        cur = [r for r in rows if r["day"][:4] == y]
        ny = len({r["day"][:4] for r in past})
        best = None
        for c in combos:
            n, a, t = stats(past, c)
            if n < 80 * ny:
                continue
            if best is None or t > best[0]:
                best = (t, c)
        pn, pa, pt = stats(cur, best[1])
        ln, la, lt = stats(cur, LIVE)
        tot_live.append(lt)
        tot_pick.append(pt)
        print("RESULT walk-forward", y, "picked", best[1], f"-> n={pn} avg={pa:+.3f} sum={pt:+.1f}",
              f"| live n={ln} avg={la:+.3f} sum={lt:+.1f}", flush=True)
    print("RESULT walk-forward total picked", round(sum(tot_pick), 1), "live", round(sum(tot_live), 1), flush=True)
    cands = dict(live=LIVE, wide=dict(LIVE, min_gap=0.75, max_gap=4.0), wide_stop3=dict(LIVE, min_gap=0.75, max_gap=4.0, stop=3.0),
                 live_stop3=dict(LIVE, stop=3.0), wide_nostop=dict(LIVE, min_gap=0.75, max_gap=4.0, stop=None))
    for name, c in cands.items():
        per = {y: (lambda st: (st[0], round(st[1], 3), round(st[2], 1)))(stats([r for r in rows if r["day"][:4] == y], c)) for y in years}
        print("RESULT fixed", name, per, flush=True)
        for ms, rk in ((0.5, 0.02), (0.5, 0.03), (0.75, 0.03)):
            eq, dd, _ = equity(rows, c, ms, rk)
            print("RESULT fixed sizing", name, ms, rk, f"CAGR={cagr(eq, (datetime.fromisoformat(rows[-1]['day']) - datetime.fromisoformat(rows[0]['day'])).days):+.1f}% maxDD={100 * dd:.1f}%", flush=True)
    # stop multiplier alone, walk-forward
    for y in years[2:]:
        past = [r for r in rows if r["day"][:4] < y]
        cur = [r for r in rows if r["day"][:4] == y]
        best = max(GRID["stop"], key=lambda k: stats(past, dict(LIVE, stop=k))[2])
        print("RESULT stop walk-forward", y, "picked", best, round(stats(cur, dict(LIVE, stop=best))[2], 1),
              "live", round(stats(cur, LIVE)[2], 1), flush=True)
    # sizing on the live filter
    span = (datetime.fromisoformat(rows[-1]["day"]) - datetime.fromisoformat(rows[0]["day"])).days
    for ms, rk in itertools.product([0.33, 0.5, 0.75, 1.0], [None, 0.01, 0.02, 0.03]):
        eq, dd, curve = equity(rows, LIVE, ms, rk)
        yr = {}
        prev = 1.0
        for y in years:
            ks = [d for d in curve if d[:4] == y]
            if ks:
                yr[y] = round(100 * (curve[ks[-1]] / prev - 1), 1)
                prev = curve[ks[-1]]
        print("RESULT sizing max_stock", ms, "risk", rk, f"CAGR={cagr(eq, span):+.1f}% maxDD={100 * dd:.1f}%", yr, flush=True)
    # sizing walk-forward: pick (max_stock, risk) by CAGR/|maxDD| on earlier years
    sz = list(itertools.product([0.33, 0.5, 0.75, 1.0], [None, 0.01, 0.02, 0.03]))
    for y in years[2:]:
        past = [r for r in rows if r["day"][:4] < y]
        cur = [r for r in rows if r["day"][:4] == y]
        sc = []
        for ms, rk in sz:
            eq, dd, _ = equity(past, LIVE, ms, rk)
            sc.append(((math.log(eq)) / max(0.02, -dd), ms, rk or 0))
        _, ms, rk = max(sc)
        rk = rk or None
        eq, dd, _ = equity(cur, LIVE, ms, rk)
        le, ld, _ = equity(cur, LIVE, 0.5, 0.02)
        print("RESULT sizing walk-forward", y, "picked", ms, rk, f"-> {100 * (eq - 1):+.1f}% dd={100 * dd:.1f}%",
              f"| live 0.5/0.02 {100 * (le - 1):+.1f}% dd={100 * ld:.1f}%", flush=True)


if __name__ == "__main__":
    main()
