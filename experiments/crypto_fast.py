"""Faster crypto momentum on real daily Coinbase data (5 years), net of 0.2% per turnover.
A) Top-3 coins by the last L days, held H days, rebalanced every H days, with/without the BTC 50-day trend filter.
B) Continuation after a big day: a coin up >= X% today -> buy at the close, hold 1 / 3 days (with/without filter).
"""
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto_test as ct  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402


def main():
    end = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    res = pmap(lambda c: ct.candles(c, 86400, end - timedelta(days=5 * 365), end), ct.COINS, workers=4)
    C = {c: {b["t"].date(): b["close"] for b in v} for c, (ok, v) in res.items() if ok and v}
    btc = C["BTC"]
    days = sorted(btc)
    def up(i):
        return btc[days[i]] > mean(btc[days[k]] for k in range(i - 49, i + 1))
    for L in (1, 3, 7):
        for Hh in (1, 3, 7):
            for filt in (False, True):
                rr, held = [], set()
                for i in range(60, len(days) - Hh, Hh):
                    d0, d1 = days[i], days[i + Hh]
                    if filt and not up(i):
                        rr.append((d0, -0.002 if held else 0.0)); held = set(); continue
                    cand = sorted(((C[c][d0] / C[c][days[i - L]] - 1, c) for c in C
                                   if C[c].get(d0) and C[c].get(days[i - L]) and C[c].get(d1)), reverse=True)
                    pick = [c for _, c in cand[:3]]
                    if not pick:
                        rr.append((d0, 0.0)); continue
                    r = mean(C[c][d1] / C[c][d0] - 1 for c in pick)
                    turn = len(set(pick) ^ held) / (2 * len(pick))
                    rr.append((d0, r - 0.002 * 2 * turn)); held = set(pick)
                ct.report(f"TOP3 L{L} H{Hh}{' +BTC' if filt else ''}", [(d, r) for d, r in rr]) if False else rep(f"TOP3 look {L}d hold {Hh}d{' +BTC' if filt else ''}", rr, 365 / Hh)
    for X in (10, 20):
        for Hh in (1, 3):
            for filt in (False, True):
                rs = []
                for i in range(60, len(days) - Hh):
                    if filt and not up(i):
                        continue
                    d0, dm, d1 = days[i], days[i - 1], days[i + Hh]
                    for c in C:
                        a, b, e = C[c].get(dm), C[c].get(d0), C[c].get(d1)
                        if a and b and e and b / a - 1 >= X / 100:
                            rs.append((d0, e / b - 1 - 0.002))
                if rs:
                    r = [x for _, x in rs]; h = len(r) // 2
                    print(f"RESULT BIGDAY >= {X}% hold {Hh}d{' +BTC' if filt else '':5s} n={len(r):4d} avg {100 * mean(r):+.2f}% "
                          f"win {100 * sum(x > 0 for x in r) / len(r):.0f}% | 1st {100 * mean(r[:h]):+.2f}% 2nd {100 * mean(r[h:]):+.2f}%", flush=True)


def rep(name, rr, per_year):
    eq, peak, mdd = 1.0, 1.0, 0.0
    for _, r in rr:
        eq *= 1 + r; peak = max(peak, eq); mdd = min(mdd, eq / peak - 1)
    yrs = len(rr) / per_year
    cagr = eq ** (1 / yrs) - 1 if eq > 0 else -1
    h = len(rr) // 2
    def g(x):
        e = 1.0
        for _, r in x:
            e *= 1 + r
        return e ** (per_year / len(x)) - 1 if x and e > 0 else -1
    print(f"RESULT {name:28s} CAGR {100 * cagr:+8.1f}% maxDD {100 * mdd:6.1f}% | 1st {100 * g(rr[:h]):+8.1f}% 2nd {100 * g(rr[h:]):+8.1f}%", flush=True)


if __name__ == "__main__":
    main()
