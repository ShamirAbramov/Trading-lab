"""Whole Tel Aviv exchange (owner 14.12: "עובדים על כל הבורסה של תל אביב"): strategies that fit every liquid stock.

Universe: every ticker in the Wikipedia pages of the TASE indices (TA-35/TA-90/TA-125/SME), each checked on Yahoo
(.TA daily bars). Liquidity on each day: median 20-day turnover >= 1M ILS (Yahoo quotes most TASE stocks in agorot).
Strategies, all long only (shorting in Tel Aviv is hard for a private trader), all at the close, realistic costs:
  A. momentum: every month hold the top N by the return over L months (skipping the last month).
  B. bounce: buy at the close after a 1-day drop of X% or more, sell H days later at the close.
Costs: 0.3% and 0.4% round trip. Honest choice: each year's parameters are picked on the years before it only.
Survivorship: only today's index members are in the list, so the past looks somewhat better than it was. Read-only.
"""
import itertools
import math
import os
import re
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

PAGES = ["TA-35_Index", "TA-125_Index", "TA-90_Index", "TA-SME60_Index"]
MIN_TURN = 1e8            # 1M ILS in agorot
YEARS = 9


def tickers(http):
    found = set()
    for p in PAGES:
        try:
            txt = http.get(f"https://en.wikipedia.org/w/index.php?title={p}&action=raw", ttl=0).decode("utf-8", "replace")
        except Exception as e:
            print("RESULT page failed", p, type(e).__name__, flush=True)
            continue
        got = set(re.findall(r"(?:TASE|tase)\s*[|:]\s*([A-Z][A-Z0-9.]{1,7})", txt))
        got |= set(re.findall(r"\|\s*([A-Z]{2,6})\s*(?:\|\||\n)", txt))
        print("RESULT page", p, len(got), flush=True)
        found |= got
    return sorted(found)


def load(prov, syms, end):
    res = pmap(lambda s: prov.daily(s + ".TA", end - timedelta(days=365 * YEARS + 30), end + timedelta(days=1)), syms, workers=6)
    D = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None) and len(ser.bars) > 300:
            D[s] = [(b.time.date(), b.close, b.close * b.volume) for b in ser.bars if b.close]
    return D


def panel(D):
    days = sorted({d for v in D.values() for d, _, _ in v})
    px = {s: {d: c for d, c, _ in v} for s, v in D.items()}
    tv = {s: {d: t for d, _, t in v} for s, v in D.items()}
    return days, px, tv


_LIQ = {}


def liquid(tv, s, days, i):
    key = (s, i)
    if key not in _LIQ:
        xs = [tv[s].get(d) for d in days[max(0, i - 20):i]]
        xs = [x for x in xs if x]
        _LIQ[key] = len(xs) >= 15 and median(xs) >= MIN_TURN
    return _LIQ[key]


def ret(px, s, d0, d1):
    a, b = px[s].get(d0), px[s].get(d1)
    if not a or not b:
        return None
    r = b / a - 1
    return r if -0.6 < r < 1.5 else None        # bad tick guard


def momentum(days, px, tv, L, N, cost):
    """Monthly rebalance at the last trading day of each month. Returns {day: daily portfolio return}."""
    month_end = [i for i in range(1, len(days)) if days[i].month != days[i - 1].month]
    out = {}
    hold, prev = [], set()
    for k, i in enumerate(month_end):
        j_back, j_skip = i - 21 * L, i - 21
        if j_back < 20:
            continue
        sc = []
        for s in px:
            if not liquid(tv, s, days, i):
                continue
            r = ret(px, s, days[j_back], days[j_skip])
            if r is not None:
                sc.append((r, s))
        sc.sort(reverse=True)
        hold = [s for _, s in sc[:N]]
        turn = len(set(hold) ^ prev) / max(1, 2 * N) if prev else 1.0
        prev = set(hold)
        nxt = month_end[k + 1] if k + 1 < len(month_end) else len(days) - 1
        first = True
        for t in range(i + 1, nxt + 1):
            rs = [ret(px, s, days[t - 1], days[t]) for s in hold]
            rs = [r for r in rs if r is not None]
            r = sum(rs) / len(rs) if rs else 0.0
            if first:
                r -= turn * cost / 100 * 2 / 2      # turnover x round-trip cost
                first = False
            out[days[t]] = r
    return out


def bounce(days, px, tv, X, H, cost, K=5):
    """Daily: buy up to K liquid stocks that fell X%+ today at the close, sell H days later. Weight 1/(K*H) each."""
    out = defaultdict(float)
    trades = []
    for i in range(21, len(days) - H):
        d0 = days[i]
        cand = []
        for s in px:
            r1 = ret(px, s, days[i - 1], d0)
            if r1 is None or r1 > -X / 100 or not liquid(tv, s, days, i):
                continue
            cand.append((r1, s))
        cand.sort()
        for _, s in cand[:K]:
            path = [ret(px, s, days[t - 1], days[t]) for t in range(i + 1, i + H + 1)]
            if any(p is None for p in path):
                continue
            w = 1.0 / (K * H)
            tot = 1.0
            for t, p in zip(range(i + 1, i + H + 1), path):
                out[days[t]] += w * p
                tot *= 1 + p
            out[days[i + H]] -= w * cost / 100
            trades.append((d0, 100 * (tot - 1) - cost))
    return dict(out), trades


def curve(daily, years=None):
    eq, peak, dd = 1.0, 1.0, 0.0
    ds = sorted(d for d in daily if years is None or str(d.year) in years)
    for d in ds:
        eq *= 1 + daily[d]
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    n = max(len(ds) / 250, 0.1)
    return 100 * (eq ** (1 / n) - 1), 100 * dd, 100 * (eq - 1)


def per_year(daily):
    out = {}
    for y in sorted({d.year for d in daily}):
        out[y] = round(curve(daily, {str(y)})[2], 1)
    return out


def main():
    http = HttpClient()
    prov = YahooProvider(http)
    end = date.today()
    syms = tickers(http)
    print("RESULT candidate tickers", len(syms), flush=True)
    D = load(prov, syms, end)
    print("RESULT with data", len(D), sorted(D)[:400], flush=True)
    days, px, tv = panel(D)
    years = sorted({d.year for d in days})
    nliq = [sum(1 for s in px if liquid(tv, s, days, i)) for i in range(len(days) - 250, len(days), 50)]
    print("RESULT liquid now (sample)", nliq, flush=True)
    try:
        idx = prov.daily("^TA125.TA", end - timedelta(days=365 * YEARS + 30), end + timedelta(days=1)).bars
        bd = {}
        for a, b in zip(idx, idx[1:]):
            bd[b.time.date()] = b.close / a.close - 1
        c, dd, _ = curve(bd)
        print("RESULT TA-125 buy and hold", f"CAGR={c:+.1f}% maxDD={dd:.1f}%", per_year(bd), flush=True)
    except Exception as e:
        print("RESULT index failed", type(e).__name__, flush=True)
    for cost in (0.3, 0.4):
        mom = {}
        for L, N in itertools.product((3, 6, 12), (10, 20)):
            mom[(L, N)] = momentum(days, px, tv, L, N, cost)
            c, dd, _ = curve(mom[(L, N)])
            print("RESULT momentum cost", cost, "L", L, "N", N, f"CAGR={c:+.1f}% maxDD={dd:.1f}%", per_year(mom[(L, N)]), flush=True)
        bo = {}
        for X, H in itertools.product((4, 6, 8), (1, 3, 5)):
            bo[(X, H)], tr = bounce(days, px, tv, X, H, cost)
            c, dd, _ = curve(bo[(X, H)])
            avg = sum(t for _, t in tr) / len(tr) if tr else 0
            print("RESULT bounce cost", cost, "X", X, "H", H, f"trades={len(tr)} avg={avg:+.3f}% CAGR={c:+.1f}% maxDD={dd:.1f}%",
                  per_year(bo[(X, H)]), flush=True)
        for name, fam in (("momentum", mom), ("bounce", bo)):
            oos = {}
            picks = []
            for y in years[3:]:
                past = {str(v) for v in years if v < y}
                best = max(fam, key=lambda k: (lambda c: c[0] / max(2.0, -c[1]))(curve(fam[k], past)))
                picks.append((y, best))
                for d, r in fam[best].items():
                    if d.year == y:
                        oos[d] = r
            c, dd, tot = curve(oos)
            print("RESULT walk-forward", name, "cost", cost, picks, f"OOS CAGR={c:+.1f}% maxDD={dd:.1f}%", per_year(oos), flush=True)


if __name__ == "__main__":
    main()
