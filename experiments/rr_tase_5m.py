"""Tel Aviv reward:risk with the real order of events: 5-minute bars (~59 sessions, Yahoo .TA), so we know whether
the stop or the target (the New York price) came first. Same gap rule (0.75-4%, liquid pairs, long+short),
entry at the first bar's open, cost 0.2%. Stop: live 3x daily vol, gap (1:1), gap/2 (2:1), gap/2.5 (2.5:1), none."""
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, median, pstdev
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import PAIRS, MIN_TURNOVER_ILS  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=500), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    intra = pmap(lambda s: prov.intraday(s, "5m", 59), list(PAIRS.values()), workers=6)
    rows = []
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
            if not o:
                continue
            gap = 100 * (implied / o - 1)
            if not (0.75 <= abs(gap) < 4):
                continue
            sgn = 1 if gap > 0 else -1
            vol = 100 * pstdev([T[tds[j]].close / T[tds[j - 1]].close - 1 for j in range(i - 20, i)])
            path = [(100 * (b.high / o - 1) * sgn if sgn > 0 else 100 * (1 - b.low / o),
                     100 * (b.low / o - 1) if sgn > 0 else -100 * (b.high / o - 1)) for b in bars]
            rows.append(dict(d=d, gap=abs(gap), vol=vol, path=path, close=100 * (bars[-1].close / o - 1) * sgn))
    rows.sort(key=lambda r: r["d"])
    if not rows:
        print("no signals")
        return
    mid = rows[len(rows) // 2]["d"]
    print(f"Tel Aviv 5-min: {len(rows)} signals {rows[0]['d']}..{rows[-1]['d']}", flush=True)

    def sim(r, stop):
        tgt = r["gap"]
        for best, worst in r["path"]:
            if worst <= -stop:                  # inside one 5-min bar: count the stop first (pessimistic)
                return -stop - 0.2
            if best >= tgt:
                return tgt - 0.2
        return r["close"] - 0.2
    for lab, fs in (("live: stop 3x vol", lambda r: max(1.0, min(8.0, 3 * r["vol"]))),
                    ("R:R 1 (stop = gap)", lambda r: r["gap"]),
                    ("R:R 2 (stop = gap/2)", lambda r: r["gap"] / 2),
                    ("R:R 2.5 (stop = gap/2.5)", lambda r: r["gap"] / 2.5),
                    ("no stop", lambda r: 99)):
        p = [sim(r, fs(r)) for r in rows]
        h1 = [sim(r, fs(r)) for r in rows if r["d"] < mid]
        h2 = [sim(r, fs(r)) for r in rows if r["d"] >= mid]
        print(f"RESULT TA5m {lab:26s}: avg {mean(p):+.3f}%/trade win {100*sum(x > 0 for x in p)/len(p):4.1f}% "
              f"| halves {mean(h1):+.3f}% / {mean(h2):+.3f}%", flush=True)


if __name__ == "__main__":
    main()
