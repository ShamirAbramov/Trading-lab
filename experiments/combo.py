"""Combining strategies instead of using one: 10 years of real daily data, monthly rebalance, net of costs.

Sleeves (monthly returns):
  MOM     top 20 by 12-1 return / 6-month vol, whole liquid market (frozen-price filter as live RULE 2)
  LOWVOL  30 lowest 1-year-volatility S&P 500 stocks
  SPY     the index
Blends: 50/50 MOM+LOWVOL; 1/3 each MOM+LOWVOL+SPY; RISKPAR = MOM & LOWVOL weighted by inverse trailing
12-month volatility; TREND-SWITCH = MOM when SPY > 200-day average, LOWVOL otherwise.
MULTI = one combined score per stock: average of percentile ranks of (12-1 momentum, low 1-year volatility,
1-month reversal, trend: price / 200-day average) -> top 20 of the whole liquid market.
Costs 0.2% per unit of turnover. Survivorship bias (today's listings) applies to every line equally.
"""
from __future__ import annotations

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


def report(name, rr):
    eq, peak, mdd = 1.0, 1.0, 0.0
    for r in rr:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    yrs = len(rr) / 12
    cagr = eq ** (1 / yrs) - 1
    sh = mean(rr) / pstdev(rr) * math.sqrt(12) if pstdev(rr) else 0
    h = len(rr) // 2
    c = lambda x: (math.prod(1 + r for r in x) ** (12 / len(x)) - 1) if x else 0
    worst12 = min((math.prod(1 + r for r in rr[i:i + 12]) - 1 for i in range(len(rr) - 11)), default=0)
    print(f"RESULT {name:14s} CAGR={100 * cagr:+6.1f}% maxDD={100 * mdd:6.1f}% Sharpe={sh:4.2f} worst12m={100 * worst12:+6.1f}% "
          f"| 1st {100 * c(rr[:h]):+6.1f}% 2nd {100 * c(rr[h:]):+6.1f}%", flush=True)


def main():
    from tradinglab.data.universe import full_universe
    sp = set(full_universe())
    whole = []
    try:
        from tradinglab.data.market_universe import fetch_directory
        whole = sorted(fetch_directory(HttpClient()))
    except Exception as e:
        print("directory failed", e)
    prov = YahooProvider(HttpClient())
    end = date.today()
    allsyms = sorted(sp | set(whole[:4000]) | {"SPY"})
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=3650 + 400), end), allsyms, workers=8)
    C, DV = {}, {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 300:
            C[s] = {b.time.date(): b.close for b in ser.bars}
            DV[s] = {b.time.date(): b.close * b.volume for b in ser.bars}
    spy = C["SPY"]
    dates = sorted(spy)
    print(f"loaded {len(C)} symbols, {len(dates)} sessions", flush=True)
    mends = [i for i in range(260, len(dates) - 1) if dates[i + 1].month != dates[i].month]

    def series(s, i, n):
        v = [C[s].get(dates[k]) for k in range(i - n, i + 1)]
        return None if None in v else v

    def feats(s, i):
        v = series(s, i, 252)
        if not v or v[-1] < 5:
            return None
        dv = [DV[s].get(dates[k]) or 0 for k in range(i - 19, i + 1)]
        if sum(dv) / 20 < 5e6:
            return None
        r = [v[k + 1] / v[k] - 1 for k in range(len(v) - 1)]
        vol6, vol12, vol1 = pstdev(r[-126:]) * 252 ** .5, pstdev(r) * 252 ** .5, pstdev(r[-20:]) * 252 ** .5
        if vol6 < 0.15 or vol1 < 0.08:                    # frozen-price filter (live RULE 2)
            return None
        mom = v[-22] / v[0] - 1
        return dict(mom=mom, mom_adj=mom / vol6, vol=vol12, rev=-(v[-1] / v[-22] - 1), trend=v[-1] / mean(v[-200:]))

    def book_ret(pick, i, j):
        rs = [C[s][dates[j]] / C[s][dates[i]] - 1 for s in pick if C[s].get(dates[j]) and C[s].get(dates[i])]
        return mean(rs) if rs else 0.0

    books = {k: [] for k in ("SPY", "MOM", "LOWVOL", "MULTI")}
    held = {k: set() for k in books}
    for i, j in zip(mends, mends[1:]):
        F = {}
        for s in C:
            if s == "SPY":
                continue
            f = feats(s, i)
            if f:
                F[s] = f
        picks = {}
        picks["MOM"] = [s for s in sorted(F, key=lambda s: -F[s]["mom_adj"])][:20]
        picks["LOWVOL"] = [s for s in sorted((s for s in F if s in sp), key=lambda s: F[s]["vol"])][:30]
        names = list(F)
        n = len(names)
        def pr(key, rev=False):
            order = sorted(names, key=lambda s: F[s][key], reverse=rev)
            return {s: k / (n - 1) for k, s in enumerate(order)}
        ranks = [pr("mom_adj"), pr("vol", rev=True), pr("rev"), pr("trend")]
        score = {s: mean(rk[s] for rk in ranks) for s in names}
        picks["MULTI"] = sorted(names, key=lambda s: -score[s])[:20]
        books["SPY"].append(spy[dates[j]] / spy[dates[i]] - 1)
        for k in ("MOM", "LOWVOL", "MULTI"):
            p = picks[k]
            turnover = len(set(p) ^ held[k]) / max(1, 2 * len(p))
            books[k].append(book_ret(p, i, j) - COST * 2 * turnover)
            held[k] = set(p)
    print(f"months {len(books['SPY'])}", flush=True)
    for k in ("SPY", "MOM", "LOWVOL", "MULTI"):
        report(k, books[k])
    M, L, S = books["MOM"], books["LOWVOL"], books["SPY"]
    report("50 MOM/50 LOW", [(a + b) / 2 for a, b in zip(M, L)])
    report("1/3 MOM+LOW+SPY", [(a + b + c) / 3 for a, b, c in zip(M, L, S)])
    rp = []
    for t in range(len(M)):
        if t < 12:
            rp.append((M[t] + L[t]) / 2)
            continue
        vm, vl = pstdev(M[t - 12:t]) or 1e-9, pstdev(L[t - 12:t]) or 1e-9
        wm = (1 / vm) / (1 / vm + 1 / vl)
        rp.append(wm * M[t] + (1 - wm) * L[t])
    report("RISKPAR M/L", rp)
    sw = []
    for t, i in enumerate(mends[:-1]):
        above = spy[dates[i]] > mean(spy[dates[k]] for k in range(i - 199, i + 1))
        sw.append(M[t] if above else L[t])
    report("TREND-SWITCH", sw)
    report("50 MULTI/50 MOM", [(a + b) / 2 for a, b in zip(books["MULTI"], M)])
    corr = (mean(a * b for a, b in zip(M, L)) - mean(M) * mean(L)) / (pstdev(M) * pstdev(L))
    print(f"RESULT correlation MOM vs LOWVOL monthly = {corr:+.2f}", flush=True)


if __name__ == "__main__":
    main()
