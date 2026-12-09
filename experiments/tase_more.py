"""More Tel Aviv trades: which OTHER dual-listed companies work with the same catch-up rule?
Per pair over the last 250 sessions (long+short, net 0.2%), then the one-account allocation (F=1, max 1/3 a trade)
for the live 13 pairs vs. live + every candidate that is positive in BOTH halves with n >= 25."""
import os
import sys
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import PAIRS as LIVE  # noqa: E402

CAND = ["FORTY", "MGIC", "KMDA", "CGEN", "EVGN", "ELLO", "ARBE", "BWAY", "NYAX", "KEN", "DRS", "PLUR", "BLRX",
        "CRNT", "SPNS", "NNOX", "INMD", "PLTK", "ITRN", "SILC", "CEVA", "RDWR", "CHKP", "WIX", "MNDY", "TARO",
        "SEDG", "INVZ", "ZIM", "GLBE", "PAYO", "CLBT", "NVCR", "ODD", "URGN", "KRNT", "MDWD", "ICCM", "ELTK",
        "RSKD", "HMNF", "TAT", "TATT", "MTLS", "ALAR", "SPRO", "GAMT", "STRS", "RADA", "MLNX", "CYBR", "FVRR"]


def pairs_all():
    p = {}
    for k, v in LIVE.items():
        p[k] = v[0] if isinstance(v, (tuple, list)) else (v if isinstance(v, str) else k + ".TA")
    return p


def main():
    prov = YahooProvider(HttpClient())
    live = pairs_all()
    cand = {c: c + ".TA" for c in CAND if c not in live}
    allp = {**live, **cand}
    end = date.today()
    syms = list(allp) + list(allp.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=1100), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    alld = sorted({d for ta in live.values() for d in D.get(ta, {})})[-500:]
    old, days = alld[:250], alld[250:]          # pick new pairs on the OLDER year, judge them on the last year
    mid = days[len(days) // 2]
    per = {}
    for us, ta in allp.items():
        U, T = D.get(us), D.get(ta)
        if not U or not T:
            print(f"PAIR {us:6s} no data")
            continue
        rows = []
        for d in alld:
            if d not in T:
                continue
            hist = [x for x in T if x < d][-250:]
            ks = [T[x].close / fx[x].close / U[x].close for x in hist if x in U and x in fx and U[x].close]
            prev = [x for x in sorted(U) if x < d]
            if len(ks) < 30 or not prev or prev[-1] not in fx or (d - prev[-1]).days > 4:
                continue
            implied = U[prev[-1]].close * median(ks) * fx[prev[-1]].close
            t = T[d]
            if not t.open:
                continue
            diff = 100 * (implied / t.open - 1)
            if 1 <= abs(diff) < 15:
                rows.append((d, (t.close / t.open - 1) * (1 if diff > 0 else -1) - 0.002))
        per[us] = rows
        if rows:
            h1 = [r for d, r in rows if d < days[0]]          # older year (selection)
            h2 = [r for d, r in rows if d >= days[0]]         # last year (judgement)
            ok = len(h1) >= 25 and mean(h1) > 0
            print(f"PAIR {us:6s} {'live' if us in live else 'new '} n={len(rows):3d} avg {100*mean(rows and [r for _, r in rows]):+.2f}% "
                  f"win {100*sum(r > 0 for _, r in rows)/len(rows):3.0f}% | older yr / last yr {100*mean(h1) if h1 else 0:+.2f}% / "
                  f"{100*mean(h2) if h2 else 0:+.2f}%{'  <== add' if ok and us not in live else ''}", flush=True)
    good_new = [u for u in cand if len([r for d, r in per.get(u, []) if d < days[0]]) >= 25 and
                mean([r for d, r in per[u] if d < days[0]]) > 0]

    def alloc(names, ds):
        book, peak, dd, n = 20000.0, 20000.0, 0.0, 0
        byd = {}
        for u in names:
            for d, r in per.get(u, []):
                byd.setdefault(d, []).append(r)
        for d in ds:
            tr = byd.get(d, [])
            if tr:
                pos = min(book / len(tr), book / 3)
                book += sum(pos * r for r in tr)
                n += len(tr)
            peak = max(peak, book)
            dd = min(dd, book / peak - 1)
        return book, n, dd
    for lab, names in (("LIVE 13", list(live)), (f"LIVE + {len(good_new)} new {good_new}", list(live) + good_new)):
        b, n, dd = alloc(names, days)
        b1 = alloc(names, [d for d in days if d < mid])[0]
        b2 = alloc(names, [d for d in days if d >= mid])[0]
        print(f"RESULT {lab}: ₪{b:,.0f} ({100*(b/20000-1):+.1f}%) trades {n} maxDD {100*dd:.1f}% | halves "
              f"{100*(b1/20000-1):+.1f}% / {100*(b2/20000-1):+.1f}%", flush=True)


if __name__ == "__main__":
    main()
