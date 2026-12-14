"""Owner (14.12): trade at reward:risk 2-2.5. What does that do to the two engines?
A) New York confirmed breakouts after the first hour: target 1 / 1.5 / 2 / 2.5 / 3 x risk (live entry and stop).
B) Tel Aviv gap rule (0.75-4%, liquid pairs, long+short, 5y daily bars): target = the New York price (the gap);
   stop = 3 x daily vol (live) vs. stop = gap / 2 and gap / 2.5 (reward:risk 2 and 2.5). Daily bars cannot tell
   which came first when both are touched: reported both ways (stop first = pessimistic, target first = optimistic).
   Cost 0.2% per trade. Halves by date."""
import os
import sys
from datetime import date, timedelta
from statistics import mean, median, pstdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def part_a():
    import radar_dayon as rd
    V = {f"T{r}": dict(target=r) for r in (1.0, 1.5, 2.5, 3.0)}
    trades = rd.collect(V)
    flags = rd.any_rule_flags(trades)
    conf = [t for t in trades if flags[id(t)] and t["mins"] > 60]
    days = sorted({t["day"] for t in conf})
    mid = days[len(days) // 2]
    print(f"A: New York confirmed after 60 min: {len(conf)} trades, {len(days)} days", flush=True)
    for name in ("T1.0", "T1.5", "T2", "T2.5", "T3.0"):
        rows = [(t["day"], t["res"][name][0] * (t["entry"] - t["stop"]) / t["entry"] * 100) for t in conf]
        p = [x for _, x in rows]
        h1 = [x for d, x in rows if d < mid]
        h2 = [x for d, x in rows if d >= mid]
        print(f"RESULT NY target {name[1:]}R: avg {mean(p):+.3f}%/trade win {100*sum(x > 0 for x in p)/len(p):4.1f}% "
              f"₪@6,667 {66.67*sum(p):+7.0f} | halves {mean(h1):+.3f}% / {mean(h2):+.3f}%", flush=True)


def part_b():
    from tradinglab.core.parallel import pmap
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    from tradinglab.tase import PAIRS, MIN_TURNOVER_ILS
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=5 * 366 + 400), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    rows = []
    for us, ta in PAIRS.items():
        U, T = D.get(us), D.get(ta)
        if not U or not T:
            continue
        tds = sorted(T)
        for i, d in enumerate(tds[260:], 260):
            prevT = tds[i - 1]
            hist = tds[i - 250:i]
            ks = [T[x].close / fx[x].close / U[x].close for x in hist if x in U and x in fx and U[x].close]
            pu = [x for x in sorted(U) if x < d]
            if len(ks) < 30 or not pu or pu[-1] not in fx or (d - pu[-1]).days > 4:
                continue
            unit = 100.0 if median(ks) > 20 else 1.0
            turn = median([T[x].close * T[x].volume / unit for x in tds[i - 20:i]])
            if turn < MIN_TURNOVER_ILS:
                continue
            implied = U[pu[-1]].close * median(ks) * fx[pu[-1]].close
            t = T[d]
            if not t.open:
                continue
            gap = 100 * (implied / t.open - 1)
            if not (0.75 <= abs(gap) < 4):
                continue
            rets = [T[tds[j]].close / T[tds[j - 1]].close - 1 for j in range(i - 20, i)]
            vol = 100 * pstdev(rets)
            sgn = 1 if gap > 0 else -1
            hi = 100 * (t.high / t.open - 1) * sgn if sgn > 0 else 100 * (1 - t.low / t.open)
            lo = 100 * (t.low / t.open - 1) * sgn if sgn > 0 else -100 * (t.high / t.open - 1)
            cl = 100 * (t.close / t.open - 1) * sgn
            rows.append(dict(d=d, gap=abs(gap), vol=vol, best=hi, worst=lo, close=cl))
    rows.sort(key=lambda r: r["d"])
    mid = rows[len(rows) // 2]["d"]
    print(f"B: Tel Aviv {len(rows)} signals {rows[0]['d']}..{rows[-1]['d']}", flush=True)

    def sim(r, stop, pess):
        tgt = r["gap"]
        hit_t, hit_s = r["best"] >= tgt, r["worst"] <= -stop
        if hit_t and hit_s:
            out = -stop if pess else tgt
        elif hit_s:
            out = -stop
        elif hit_t:
            out = tgt
        else:
            out = r["close"]
        return out - 0.2
    for lab, fs in (("live: stop 3x vol", lambda r: max(1.0, min(8.0, 3 * r["vol"]))),
                    ("R:R 1 (stop = gap)", lambda r: r["gap"]),
                    ("R:R 2 (stop = gap/2)", lambda r: r["gap"] / 2),
                    ("R:R 2.5 (stop = gap/2.5)", lambda r: r["gap"] / 2.5),
                    ("no stop, target or close", lambda r: 99)):
        for pess in (True, False):
            p = [sim(r, fs(r), pess) for r in rows]
            h1 = [sim(r, fs(r), pess) for r in rows if r["d"] < mid]
            h2 = [sim(r, fs(r), pess) for r in rows if r["d"] >= mid]
            print(f"RESULT TA {lab:26s} {'stop-first ' if pess else 'target-first'}: avg {mean(p):+.3f}%/trade "
                  f"win {100*sum(x > 0 for x in p)/len(p):4.1f}% | halves {mean(h1):+.3f}% / {mean(h2):+.3f}%", flush=True)


if __name__ == "__main__":
    part_b()
    part_a()
