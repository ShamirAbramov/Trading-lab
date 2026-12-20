"""Daily profit target: what stopping for the day at a profit goal does to the Tel Aviv robot (owner 20.12: "מגיעים ליעד
שלנו ומפסיקים לאותו היום").

PRE-REGISTERED 2026-12-20 ~07:00 UTC, before the run. Data: Yahoo 5-minute bars of the Tel Aviv pairs (~59 sessions,
the most Yahoo gives) and daily bars for the plan, exactly as experiments/rr_tase_5m.py. The robot's live rule: entry
at the first bar's open when the open is 0.75%-4% away from the New York price, long or short; exits on 5-minute bars:
protective stop 3x daily volatility (1%-8%), the New York price (target), the first close on the wrong side of VWAP
after the first 15 minutes; cost 0.2% round trip; ₪3,000 a trade, account ₪20,000; the day loss stop: when the day's
trades together are down 2% of the account, everything still open is closed at that bar's close.
Daily profit target T (variants: none, 0.5%, 1%, 1.5%, 2%, 3% of the account): when the day's trades together (closed
at their exit, open at the bar's close) reach +T, everything still open is closed at that bar's close and nothing new
is opened that day. Reported per variant: total and average day P&L, share of days that hit T, what those days made
with and without T (what the cut gave up or saved), best and worst day, and per half of the sample.
There is no pass mark: this shows both sides for the owner's choice of T.
Writes out/day_target.json; prints DT_JSON lines.
"""
import json
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import median, pstdev
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IL = ZoneInfo("Asia/Jerusalem")
ACCOUNT, SIZE, COST, LOSS = 20000.0, 3000.0, 0.2, 0.02
TARGETS = [None, 0.005, 0.01, 0.015, 0.02, 0.03]
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/day_target.json", "w"), indent=1, default=str)
    print("DT_JSON " + json.dumps({k: v}, default=str), flush=True)


def trade_path(bars, sgn, stop, tgt):
    """Per bar: (time, % from entry at the bar's close, exited?) until the trade's own exit. Live rule order:
    stop first in a bar, then the New York price, then the VWAP exit (after 3 bars)."""
    o = bars[0].open
    pv = vv = 0.0
    out = []
    for k, b in enumerate(bars):
        pv += (b.high + b.low + b.close) / 3 * (b.volume or 0)
        vv += b.volume or 0
        worst = 100 * ((b.low if sgn > 0 else b.high) / o - 1) * sgn
        best = 100 * ((b.high if sgn > 0 else b.low) / o - 1) * sgn
        if worst <= -stop:
            out.append((b.time, -stop, True))
            return out
        if best >= tgt:
            out.append((b.time, tgt, True))
            return out
        r = 100 * (b.close / o - 1) * sgn
        if k >= 3 and vv and (b.close - pv / vv) * sgn < 0:
            out.append((b.time, r, True))
            return out
        out.append((b.time, r, False))
    out[-1] = (out[-1][0], out[-1][1], True)
    return out


def run_day(paths, target):
    """paths: list of trade paths. Returns (day P&L in ₪, hit_target?, hit_loss?)."""
    times = sorted({t for p in paths for t, _, _ in p})
    final = [None] * len(paths)
    for tm in times:
        tot, still = 0.0, []
        for i, p in enumerate(paths):
            if final[i] is not None:
                tot += final[i]
                continue
            seen = [x for x in p if x[0] <= tm]
            if not seen:
                continue
            r = SIZE * (seen[-1][1] - COST) / 100
            if seen[-1][2]:
                final[i] = r
                tot += r
            else:
                tot += r
                still.append((i, r))
        if tot <= -LOSS * ACCOUNT and still:
            for i, r in still:
                final[i] = r
            return sum(final), False, True
        if target is not None and tot >= target * ACCOUNT and still:
            for i, r in still:
                final[i] = r
            return sum(final), True, False
        if target is not None and tot >= target * ACCOUNT and not still and all(f is not None for f in final):
            return sum(final), True, False
    for i, p in enumerate(paths):
        if final[i] is None:
            final[i] = SIZE * (p[-1][1] - COST) / 100
    tot = sum(final)
    return tot, bool(target is not None and tot >= target * ACCOUNT), False


def main():
    from tradinglab.core.parallel import pmap
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    from tradinglab.tase import MIN_TURNOVER_ILS, PAIRS
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=500), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    intra = pmap(lambda s: prov.intraday(s, "5m", 59), list(PAIRS.values()), workers=6)
    days = defaultdict(list)
    for us, ta in PAIRS.items():
        U, T = D.get(us), D.get(ta)
        ok, si = intra.get(ta, (False, None))
        if not U or not T or not ok or not getattr(si, "bars", None):
            continue
        by = defaultdict(list)
        for b in si.bars:
            by[b.time.astimezone(IL).date()].append(b)
        tds = sorted(T)
        for d, bars in by.items():
            if d not in T or len(bars) < 20:
                continue
            i = tds.index(d)
            hist = tds[max(0, i - 250):i]
            ks = [T[x].close / fx[x].close / U[x].close for x in hist if x in U and x in fx and U[x].close]
            pu = [x for x in sorted(U) if x < d]
            if len(ks) < 30 or not pu or pu[-1] not in fx or (d - pu[-1]).days > 4:
                continue
            unit = 100.0 if median(ks) > 20 else 1.0
            if median([T[x].close * T[x].volume / unit for x in tds[i - 20:i]]) < MIN_TURNOVER_ILS:
                continue
            implied = U[pu[-1]].close * median(ks) * fx[pu[-1]].close
            o = bars[0].open
            if not o or not (bars[0].volume or 0):
                continue
            gap = 100 * (implied / o - 1)
            if not (0.75 <= abs(gap) < 4):
                continue
            sgn = 1 if gap > 0 else -1
            vol = 100 * pstdev([T[tds[j]].close / T[tds[j - 1]].close - 1 for j in range(i - 20, i)])
            stop = max(1.0, min(8.0, 3 * vol))
            days[d].append(trade_path(sorted(bars, key=lambda b: b.time), sgn, stop, abs(gap)))
    ds = sorted(days)
    emit("data", dict(days=len(ds), trades=sum(len(v) for v in days.values()),
                      first=str(ds[0]) if ds else None, last=str(ds[-1]) if ds else None))
    if not ds:
        return
    base = {d: run_day(days[d], None)[0] for d in ds}
    mid = ds[len(ds) // 2]
    for T_ in TARGETS:
        r = {d: run_day(days[d], T_) for d in ds}
        pnl = [r[d][0] for d in ds]
        hit = [d for d in ds if r[d][1]]
        out = dict(target_ils=None if T_ is None else round(T_ * ACCOUNT),
                   total_ils=round(sum(pnl), 0), avg_day_ils=round(sum(pnl) / len(ds), 1),
                   days_hit=len(hit), share_days_hit=round(len(hit) / len(ds), 3),
                   hit_days_with_target=round(sum(r[d][0] for d in hit), 0),
                   hit_days_without_target=round(sum(base[d] for d in hit), 0),
                   best_day=round(max(pnl), 0), worst_day=round(min(pnl), 0),
                   positive_days=round(sum(p > 0 for p in pnl) / len(ds), 3),
                   halves=[round(sum(r[d][0] for d in ds if d < mid), 0), round(sum(r[d][0] for d in ds if d >= mid), 0)])
        emit("target_" + ("none" if T_ is None else f"{T_:.3f}"), out)
    print("DT_DONE")


if __name__ == "__main__":
    main()
