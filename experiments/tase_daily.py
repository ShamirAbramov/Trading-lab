"""Tel Aviv catch-up after New York, daily data, 5 years, Israeli dual-listed stocks.

Each evening New York trades the same company while Tel Aviv is closed. Next morning Tel Aviv opens.
implied = yesterday's New York close x ratio x USD/ILS (ratio measured as the median TASE/US price relation).
gap_diff = implied / Tel Aviv open - 1. If Tel Aviv opens BELOW what New York implies (gap_diff > 0), does it rise
from the open to the close that day (and vice versa)? Trade: buy (or short) at the Tel Aviv open, sell at the close.
Cost ~0.2% round trip deducted in the TRADE lines. Halves split by date.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tase_dual import PAIRS  # noqa: E402

COST = 0.2


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=5 * 365), end), syms, workers=6)
    D = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None):
            D[s] = {b.time.date(): b for b in ser.bars}
    fx = D.get("ILS=X", {})
    rows = []
    for us, ta in PAIRS.items():
        U, T = D.get(us), D.get(ta)
        if not U or not T:
            continue
        ud = sorted(U)
        ks = [T[d].close / fx[d].close / U[d].close for d in T if d in U and d in fx and U[d].close and fx[d].close]
        if len(ks) < 100:
            continue
        k = median(ks)
        for d in sorted(T):
            prev = [x for x in ud[-2000:] if x < d]
            if not prev:
                continue
            pu = prev[-1]
            if (d - pu).days > 4 or pu not in fx:
                continue
            implied = U[pu].close * k * fx[pu].close
            t = T[d]
            if not t.open or t.open <= 0:
                continue
            diff = 100 * (implied / t.open - 1)
            if abs(diff) > 15:
                continue
            rows.append(dict(sym=us, day=d, diff=diff, oc=100 * (t.close / t.open - 1)))
    rows.sort(key=lambda r: r["day"])
    print(f"observations {len(rows)} stocks {len({r['sym'] for r in rows})} from {rows[0]['day'] if rows else '-'}", flush=True)
    mid = rows[len(rows) // 2]["day"] if rows else None
    by = defaultdict(list)
    for r in rows:
        x = r["diff"]
        b = "a. < -2%" if x < -2 else "b. -2..-1%" if x < -1 else "c. -1..-0.3%" if x < -0.3 else "d. ~0" if x < 0.3 \
            else "e. +0.3..+1%" if x < 1 else "f. +1..+2%" if x < 2 else "g. > +2%"
        by[b].append(r)
    for b in sorted(by):
        g = by[b]
        print(f"RESULT {b:14s} n={len(g):5d} TA open->close avg {mean(r['oc'] for r in g):+.2f}% med {median(r['oc'] for r in g):+.2f}% "
              f"up {100 * sum(r['oc'] > 0 for r in g) / len(g):3.0f}%", flush=True)
    for thr in (0.5, 1.0, 2.0):
        for side in ("both", "long only"):
            sel = [r for r in rows if abs(r["diff"]) >= thr and (side == "both" or r["diff"] > 0)]
            t = [(r["oc"] if r["diff"] > 0 else -r["oc"]) - COST for r in sel]
            if not t:
                continue
            h1 = [x for r, x in zip(sel, t) if r["day"] < mid]
            h2 = [x for r, x in zip(sel, t) if r["day"] >= mid]
            print(f"RESULT TRADE |diff|>={thr}% {side:9s} n={len(t):5d} avg {mean(t):+.3f}% net win {100 * sum(x > 0 for x in t) / len(t):3.0f}% "
                  f"| 1st {mean(h1) if h1 else 0:+.3f}% ({len(h1)}) 2nd {mean(h2) if h2 else 0:+.3f}% ({len(h2)})", flush=True)


if __name__ == "__main__":
    main()
