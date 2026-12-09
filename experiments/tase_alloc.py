"""How much of the ONE ₪20,000 account should go to the Tel Aviv catch-up each morning? No leverage:
the day's Tel Aviv money (F x account) is split between the trades that trigger, each capped at C x account.
Long-only (a cash account) vs long+short. Last 126 and 250 Tel Aviv sessions, compounding, net 0.2% per trade."""
import os
import sys
from datetime import date, timedelta
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def load(prov):
    from tase_dual import PAIRS
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=1100), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    days = sorted({d for ta in PAIRS.values() for d in D.get(ta, {})})[-250:]
    per_day = {}
    for d in days:
        trig = []
        for us, ta in PAIRS.items():
            U, T = D.get(us), D.get(ta)
            if not U or not T or d not in T:
                continue
            hist = [x for x in T if x < d][-250:]
            ks = [T[x].close / fx[x].close / U[x].close for x in hist if x in U and x in fx and U[x].close]
            prev = [x for x in sorted(U) if x < d]
            if len(ks) < 30 or not prev or prev[-1] not in fx or (d - prev[-1]).days > 4:
                continue
            implied = U[prev[-1]].close * median(ks) * fx[prev[-1]].close
            t = T[d]
            diff = 100 * (implied / t.open - 1)
            if 1 <= abs(diff) < 15:
                trig.append((diff > 0, (t.close / t.open - 1) * (1 if diff > 0 else -1) - 0.002))
        per_day[d] = trig
    return days, per_day


def run(days, per_day, F, C, longs_only):
    book, peak, dd, n, w, worst = 20000.0, 20000.0, 0.0, 0, 0, 0.0
    for d in days:
        trig = [r for lg, r in per_day[d] if lg or not longs_only]
        if trig:
            pos = min(book * F / len(trig), book * C)
            pnl = sum(pos * r for r in trig)
            worst = min(worst, pnl)
            book += pnl
            n += len(trig)
            w += sum(r > 0 for r in trig)
        peak = max(peak, book)
        dd = min(dd, book / peak - 1)
    return book, n, w, dd, worst


def main():
    days, per_day = load(YahooProvider(HttpClient()))
    print(f"sessions {len(days)} {days[0]}..{days[-1]}")
    for span in (126, 250):
        ds = days[-span:]
        mid = len(ds) // 2
        for lo in (True, False):
            for F in (0.5, 0.75, 1.0):
                for C in (1 / 3, 0.5, 1.0):
                    b, n, w, dd, worst = run(ds, per_day, F, C, lo)
                    b1 = run(ds[:mid], per_day, F, C, lo)[0]
                    b2 = run(ds[mid:], per_day, F, C, lo)[0]
                    print(f"RESULT {span}d {'LONG ' if lo else 'L+S  '} F={F:.2f} C={C:.2f}: ₪{b:,.0f} ({100*(b/20000-1):+.1f}%) "
                          f"trades {n} win {100*w/max(1,n):.0f}% maxDD {100*dd:.1f}% worst day ₪{worst:,.0f} | "
                          f"halves {100*(b1/20000-1):+.1f}% / {100*(b2/20000-1):+.1f}%", flush=True)


if __name__ == "__main__":
    main()
