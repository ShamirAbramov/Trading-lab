"""Is the Tel Aviv edge real or a stale-open artifact? For thin stocks Yahoo's daily 'open' can be the base price
(yesterday's close) instead of a real opening-auction trade. Per pair: share of signal days whose open == previous
close (to the agora) or open == the day's high/low, and the average return WITH vs WITHOUT those days."""
import os
import sys
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import PAIRS  # noqa: E402

NEW = ["CGEN", "EVGN", "ARBE", "BWAY", "NYAX", "KEN", "PLUR", "TATT", "ALAR"]


def main():
    prov = YahooProvider(HttpClient())
    allp = {**PAIRS, **{c: c + ".TA" for c in NEW}}
    end = date.today()
    syms = list(allp) + list(allp.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=800), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    tot_clean, tot_all = [], []
    for us, ta in allp.items():
        U, T = D.get(us), D.get(ta)
        if not U or not T:
            continue
        tds = sorted(T)[-250:]
        rows = []
        for i, d in enumerate(tds):
            hist = [x for x in T if x < d][-250:]
            ks = [T[x].close / fx[x].close / U[x].close for x in hist if x in U and x in fx and U[x].close]
            prev = [x for x in sorted(U) if x < d]
            pt = [x for x in sorted(T) if x < d]
            if len(ks) < 30 or not prev or not pt or prev[-1] not in fx or (d - prev[-1]).days > 4:
                continue
            implied = U[prev[-1]].close * median(ks) * fx[prev[-1]].close
            t = T[d]
            if not t.open:
                continue
            diff = 100 * (implied / t.open - 1)
            if 1 <= abs(diff) < 15:
                r = (t.close / t.open - 1) * (1 if diff > 0 else -1) - 0.002
                stale = abs(t.open - T[pt[-1]].close) < 1e-6 * max(1, t.open)        # open == yesterday's close only
                vol = t.volume
                rows.append((r, stale, vol, t.close * vol))
        if not rows:
            continue
        clean = [r for r, s, _, _ in rows if not s]
        st = [r for r, s, _, _ in rows if s]
        tv = median([x for *_, x in rows])
        tot_all += [r for r, *_ in rows]
        tot_clean += clean
        print(f"STALE {us:5s} n={len(rows):3d} stale-open {100*len(st)/len(rows):3.0f}% | all {100*mean([r for r, *_ in rows]):+.2f}% "
              f"| clean {100*mean(clean) if clean else 0:+.2f}% (n={len(clean)}) | stale {100*mean(st) if st else 0:+.2f}% "
              f"| median daily turnover {tv/100 if tv > 1e7 else tv:,.0f}", flush=True)
    print(f"RESULT all pairs: all {100*mean(tot_all):+.3f}% n={len(tot_all)} | clean only {100*mean(tot_clean):+.3f}% n={len(tot_clean)}")


if __name__ == "__main__":
    main()
