"""What if we had run the system with compounding over the last ~6 months? Real data, paper money, net of costs.

1. Tel Aviv catch-up: book 20,000 ILS; each triggered trade uses half of the CURRENT book (and the book is split
   equally if more trades trigger the same day). Last 126 Tel Aviv sessions.
2. Breakout robot: account 20,000 ILS; risk 2.5% of CURRENT equity per trade, max 4 entries/day, position <= equity,
   the live 'any breakout already won today' rule, 2R target / stop / close. Minute data only exists for ~58 sessions.
3. Combined book: 20,000 ILS, 50% momentum top-20 + 50% 30 calmest S&P 500, rebalanced each month-end, 6 months.
"""
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

START = 20000.0


class S:
    def __init__(self, bars):
        self.bars = bars


def tel_aviv(prov):
    from tase_dual import PAIRS
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=900), end), syms, workers=6)
    D = {s: {b.time.date(): b for b in r.bars} for s, (ok, r) in res.items() if ok and getattr(r, "bars", None)}
    fx = D["ILS=X"]
    days = sorted({d for ta in PAIRS.values() for d in D.get(ta, {})})[-126:]
    book, curve, n_tr, wins = START, [], 0, 0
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
            if abs(diff) >= 1 and abs(diff) < 15:
                ret = (t.close / t.open - 1) * (1 if diff > 0 else -1) - 0.002
                trig.append(ret)
        if trig:
            pos = min(book / 2, book / len(trig))
            pnl = sum(pos * r for r in trig)
            book += pnl
            n_tr += len(trig)
            wins += sum(r > 0 for r in trig)
        curve.append((d, book))
    print(f"RESULT TEL-AVIV {days[0]}..{days[-1]} trades {n_tr} win {100 * wins / max(1, n_tr):.0f}% "
          f"final {book:,.0f} ILS ({100 * (book / START - 1):+.1f}%)", flush=True)
    for d, b in curve[::21]:
        print(f"RESULT TEL-AVIV curve {d} {b:,.0f}", flush=True)


def robot(prov):
    import radar_exits as rx
    rx.VARIANTS.clear()
    rx.VARIANTS["T2"] = dict(target=2.0)
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    syms = list(full_universe())
    try:
        from tradinglab.data.market_universe import fetch_directory
        syms += sorted(fetch_directory(http))[:2500]
    except Exception as e:
        print("directory failed", e)
    syms = list(dict.fromkeys(syms))
    end = date.today()
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=130), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-20:]) / 20 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 40}
    pick = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6][:600]
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick + ["SPY"], workers=8)
    spy_weak_at = {}
    trades = []
    for s in pick:
        ok, si = ri.get(s, (False, None))
        if not ok or not getattr(si, "bars", None) or s in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        daily = rd[s][1].bars
        by = defaultdict(list)
        for b in si.bars:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in sorted(by.items()):
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if len(prior) < 21 or len(bars) < 30:
                continue
            for t in rx.day_trades(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak_at):
                t.update(symbol=s, day=d)
                trades.append(t)
    byday = defaultdict(list)
    for t in trades:
        byday[t["day"]].append(t)
    eq, curve, n, wins = START, [], 0, 0
    for d in sorted(byday):
        v = sorted(byday[d], key=lambda t: t["t"])
        taken = 0
        for t in v:
            done = [u for u in v if u["res"]["T2"][1] <= t["t"]]
            if not any(u["res"]["T2"][0] > 0 for u in done) or taken >= 4:
                continue
            R = t["res"]["T2"][0]
            eq += R * eq * 0.025                 # risk 2.5% of current equity (position cap rarely binds at 1-6% stops)
            taken += 1
            n += 1
            wins += R > 0
        curve.append((d, eq))
    days = sorted(byday)
    print(f"RESULT ROBOT {days[0]}..{days[-1]} ({len(days)} sessions) trades {n} win {100 * wins / max(1, n):.0f}% "
          f"final {eq:,.0f} ILS ({100 * (eq / START - 1):+.1f}%)", flush=True)
    for d, b in curve[::10]:
        print(f"RESULT ROBOT curve {d} {b:,.0f}", flush=True)


def combined_book(prov):
    from tradinglab import combined
    from tradinglab.data.universe import SP500
    from tradinglab.data.market_universe import fetch_directory
    http = HttpClient()
    syms = sorted(set(SP500) | set(sorted(fetch_directory(http))[:3500]) | {"SPY"})
    end = date.today()
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=700), end), syms, workers=8)
    D = {s: r.bars for s, (ok, r) in res.items() if ok and getattr(r, "bars", None) and len(r.bars) > 300}
    spy = D["SPY"]
    dates = [b.time.date() for b in spy]
    mends = [i for i in range(len(dates) - 1) if dates[i + 1].month != dates[i].month][-7:]
    eq, held = START, {}
    spy0 = spy[mends[0]].close
    for a, b in zip(mends, mends[1:] + [len(dates) - 1]):
        cut = dates[a]
        view = {s: S([x for x in bars if x.time.date() <= cut]) for s, bars in D.items()}
        tg = combined.targets(view, [s for s in SP500 if s in view])
        px = lambda s, d: next((x.close for x in reversed(D[s]) if x.time.date() <= d), None)
        r = 0.0
        for s, t in tg.items():
            p0, p1 = px(s, cut), px(s, dates[b])
            if p0 and p1:
                r += t["weight"] * (p1 / p0 - 1)
        eq *= (1 + r) * (1 - 0.002 * (1.0 if not held else 0.5))
        held = tg
        print(f"RESULT COMBINED month to {dates[b]} {eq:,.0f} ILS", flush=True)
    print(f"RESULT COMBINED final {eq:,.0f} ILS ({100 * (eq / START - 1):+.1f}%) | S&P 500 {100 * (spy[-1].close / spy0 - 1):+.1f}%", flush=True)


def main():
    prov = YahooProvider(HttpClient())
    for f in (tel_aviv, robot, combined_book):
        try:
            f(prov)
        except Exception as e:
            print(f"RESULT {f.__name__} failed: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
