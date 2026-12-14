"""Cross-sectional momentum (the classic, most-studied momentum strategy) on real data.

Each month-end: rank stocks by return over the last 12 months EXCLUDING the most recent month (12-1),
buy the top N equally weighted at the next session's open, hold one month. Variants:
  * N = 10 / 20 / 30, universe = S&P 500 list / whole liquid market
  * regime filter: hold cash when SPY < its 200-day average
  * volatility-adjusted ranking (12-1 return / 6-month daily volatility)
Costs: 0.2% per unit of turnover (commission + spread + slippage). Compared with SPY buy-and-hold.
Reports CAGR, max drawdown, Sharpe, % positive months, by early/late half. Survivorship bias applies
(today's listings only) -> optimistic; treat results as an upper bound.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date, timedelta
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.002


def month_ends(dates):
    out = []
    for i in range(len(dates) - 1):
        if dates[i].month != dates[i + 1].month:
            out.append(i)
    return out


def run(px, spy, dates, n, regime, voladj, members):
    """px: {sym: {date: (open, close)}}; returns monthly returns list [(date, ret)]."""
    idx = {d: i for i, d in enumerate(dates)}
    ends = month_ends(dates)
    rets, held = [], set()
    spy_close = [spy.get(d, (None, None))[1] for d in dates]
    for k in range(13, len(ends) - 1):
        t = ends[k]
        d_t, d_1m, d_12m = dates[t], dates[ends[k - 1]], dates[ends[k - 12]]
        entry_i, exit_i = t + 1, ends[k + 1] + 1 if ends[k + 1] + 1 < len(dates) else ends[k + 1]
        risk_on = True
        if regime:
            w = [c for c in spy_close[max(0, t - 199):t + 1] if c]
            risk_on = len(w) >= 150 and spy_close[t] and spy_close[t] > sum(w) / len(w)
        scores = []
        if risk_on:
            for s, p in px.items():
                if members and s not in members:
                    continue
                a, b, c = p.get(d_12m), p.get(d_1m), p.get(d_t)
                if not a or not b or not c or a[1] <= 0 or c[1] < 5:
                    continue
                r = b[1] / a[1] - 1
                if voladj:
                    cl = [p[dates[j]][1] for j in range(max(0, t - 126), t + 1) if dates[j] in p]
                    rr = [cl[j] / cl[j - 1] - 1 for j in range(1, len(cl)) if cl[j - 1] > 0]
                    v = pstdev(rr) if len(rr) > 60 else None
                    if not v:
                        continue
                    if os.environ.get("FROZEN_FILTER"):          # same guard as tradinglab/momentum.py (RULE 2)
                        v1 = pstdev(rr[-20:]) if len(rr) >= 20 else 0
                        if v * 252 ** .5 < 0.15 or v1 * 252 ** .5 < 0.08:
                            continue
                    r = r / v
                scores.append((r, s))
        pick = [s for _, s in sorted(scores, reverse=True)[:n]]
        new = set(pick)
        turnover = (len(new ^ held) / max(1, n)) if new or held else 0
        if pick:
            rs = []
            for s in pick:
                o = px[s].get(dates[entry_i]); e = px[s].get(dates[exit_i])
                if o and e and o[0] > 0:
                    rs.append(e[0] / o[0] - 1)
            r = mean(rs) if rs else 0.0
        else:
            r = 0.0
        rets.append((d_t, r - COST * turnover))
        held = new
    return rets


def stats(rets):
    if not rets:
        return "n=0"
    eq, peak, mdd = 1.0, 1.0, 0.0
    for _, r in rets:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    yrs = len(rets) / 12
    cagr = eq ** (1 / yrs) - 1 if yrs > 0 and eq > 0 else -1
    rr = [r for _, r in rets]
    sh = mean(rr) / pstdev(rr) * math.sqrt(12) if pstdev(rr) > 0 else 0
    return (f"months={len(rr):3d} CAGR={100 * cagr:+6.1f}% maxDD={100 * mdd:6.1f}% Sharpe={sh:4.2f} "
            f"pos_months={100 * sum(r > 0 for r in rr) / len(rr):4.1f}% worst_month={100 * min(rr):+.1f}% "
            f"lose_streak={max_streak(rr)}m")


def max_streak(rr):
    best = cur = 0
    for r in rr:
        cur = cur + 1 if r < 0 else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--frozen", action="store_true", help="exclude frozen-price stocks (live RULE 2)")
    a = ap.parse_args()
    if a.frozen:
        os.environ["FROZEN_FILTER"] = "1"
    from tradinglab.data.universe import full_universe
    syms = full_universe()
    whole = []
    try:
        from tradinglab.data.market_universe import fetch_directory
        whole = sorted(fetch_directory(HttpClient()))
    except Exception as e:
        print("directory failed", e)
    prov = YahooProvider(HttpClient())
    end = date.today()
    allsyms = sorted(set(syms) | set(whole[:4000]))
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=int(365 * a.years)), end), allsyms, workers=8)
    px = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 300:
            med = sorted(b.close * b.volume for b in ser.bars[-250:])[125]
            px[s] = {b.time.date(): (b.open, b.close, b.close * b.volume) for b in ser.bars}
            px[s]["_dv"] = med
    spy = {d: v for d, v in px.get("SPY", {}).items() if d != "_dv"}
    dates = sorted(spy)
    liquid = {s for s, p in px.items() if p.get("_dv", 0) >= 5e6}
    for p in px.values():
        p.pop("_dv", None)
    print(f"loaded {len(px)} symbols; liquid {len(liquid)}; sessions {len(dates)}", flush=True)
    sp = set(syms)
    bh = []
    ends = month_ends(dates)
    for k in range(13, len(ends) - 1):
        t0, t1 = ends[k] + 1, ends[k + 1] + 1 if ends[k + 1] + 1 < len(dates) else ends[k + 1]
        bh.append((dates[ends[k]], spy[dates[t1]][0] / spy[dates[t0]][0] - 1))
    mid = bh[len(bh) // 2][0] if bh else None
    print("RESULT SPY buy&hold     ", stats(bh), "| 1st", stats([x for x in bh if x[0] < mid]), "| 2nd", stats([x for x in bh if x[0] >= mid]))
    for uni_name, members in (("S&P list", sp), ("whole liquid", liquid)):
        for n in (5, 10, 20):
            for regime in (False, True):
                for voladj in ((True,) if os.environ.get("ONLY_VOLADJ") else (False, True)):
                    r = run(px, spy, dates, n, regime, voladj, members)
                    lab = f"{uni_name:12s} top{n:<2d} {'regime' if regime else 'always'} {'voladj' if voladj else 'raw   '}"
                    print("RESULT", lab, stats(r), "| 1st", stats([x for x in r if x[0] < mid]), "| 2nd", stats([x for x in r if x[0] >= mid]), flush=True)


if __name__ == "__main__":
    main()
