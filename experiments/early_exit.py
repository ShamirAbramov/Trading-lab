"""Owner 14.12: "היינו צריכים לצאת מהעסקאות האלו הרבה לפני ולא לחכות לסטופ" + "אפשר להחזיק מניה גם כמה ימים אם
יש כיוון טוב". Two tests on 5-minute bars (~59 sessions, Yahoo), with costs, first half vs second half of the days.

A. Tel Aviv gap robot (same rule as live: gap 0.75-4% vs the New York price, liquid pairs, long + short, entry at the
   first bar's open, stop 3x daily vol (2-8%), target the New York price, else out at the close; cost 0.2%).
   Early exits added on top of that:
     time15 / time30 / time60   out at that bar's close if the trade is not in profit
     vwap                       out at the first 5-min close on the wrong side of VWAP (after the first 15 min)
     orlow                      out at the first close beyond the first 15 minutes' low (high for a short)
     tight1                     after the first 15 min the stop tightens to 1% from the entry
   Also: what each rule did on 14.12.2026 (ESLT short, ICL long).
B. New York opening momentum (orb5 / pullback / vwap of tradinglab.missed, entries until 11:30 ET, long only,
   S&P 500 + extras on days they open 3%+ up, first-candle volume 2x+ normal; cost 0.25%; target 2R):
     close        out at the close at the latest (today's live rule)
     time30/time60, vwap   early exits as above
     hold         a trade still open at the close is HELD overnight when the day closes above VWAP, above the
                  first 5 minutes' high and in the top 30% of the day's range; then out on a break of the entry
                  day's low (stop), or at a close below that day's VWAP / below the previous close, max 5 days.
Read-only research.
"""
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, median, pstdev
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402
from tradinglab.missed import signals, vwap  # noqa: E402
from tradinglab.tase import MIN_TURNOVER_ILS, PAIRS  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")


def stats(name, rows, key):
    if not rows:
        return
    ds = sorted({r["d"] for r in rows})
    mid = ds[len(ds) // 2]
    a = [r[key] for r in rows if r["d"] < mid]
    b = [r[key] for r in rows if r["d"] >= mid]
    p = a + b
    print("RESULT", name, f"{key:8s} n={len(p)} avg={mean(p):+.3f}% win={100 * mean(x > 0 for x in p):.0f}% sum={sum(p):+.1f}%",
          f"| first {mean(a) if a else 0:+.3f} second {mean(b) if b else 0:+.3f}", flush=True)


# ------------------------------------------------------------------ A. Tel Aviv
def tase(prov):
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.daily(s, end - timedelta(days=500), end + timedelta(days=1)), syms, workers=6)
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
            sg = 1 if gap > 0 else -1
            vol = 100 * pstdev([T[tds[j]].close / T[tds[j - 1]].close - 1 for j in range(i - 20, i)])
            stop = max(2.0, min(8.0, 3 * vol))
            r = dict(d=d, sym=us, side="קנייה" if sg > 0 else "שורט")
            for rule in ("base", "time15", "time30", "time60", "vwap", "orlow", "tight1"):
                r[rule] = sim_ta(bars, o, sg, abs(gap), stop, rule) - 0.2
            rows.append(r)
    print("RESULT TASE signals", len(rows), flush=True)
    for rule in ("base", "time15", "time30", "time60", "vwap", "orlow", "tight1"):
        stats("TASE", rows, rule)
    for r in rows:
        if r["d"] == date(2026, 12, 14):
            print("RESULT TASE today", r["sym"], r["side"], {k: round(v, 2) for k, v in r.items() if k not in ("d", "sym", "side")}, flush=True)


def sim_ta(bars, o, sg, tgt, stop, rule):
    vw = vwap(bars)
    orl = min(b.low for b in bars[:3]) if sg > 0 else max(b.high for b in bars[:3])
    for k, b in enumerate(bars):
        worst = 100 * ((b.low if sg > 0 else b.high) / o - 1) * sg
        best = 100 * ((b.high if sg > 0 else b.low) / o - 1) * sg
        st = 1.0 if rule == "tight1" and k >= 3 else stop
        if worst <= -st:
            return -st
        if best >= tgt:
            return tgt
        now = 100 * (b.close / o - 1) * sg
        mins = 5 * (k + 1)
        if rule.startswith("time") and mins == int(rule[4:]) and now <= 0:
            return now
        if rule == "vwap" and k >= 3 and (b.close - vw[k]) * sg < 0:
            return now
        if rule == "orlow" and k >= 3 and (b.close - orl) * sg < 0:
            return now
    return 100 * (bars[-1].close / o - 1) * sg


# ------------------------------------------------------------------ B. New York
def ny(prov):
    end = date.today()
    syms = sorted(set(SP500) | set(EXTRAS))
    got = pmap(lambda s: prov.intraday(s, "5m", 59), syms, workers=8)
    rows = []
    for s, (ok, ser) in got.items():
        if not ok or not getattr(ser, "bars", None):
            continue
        by = defaultdict(list)
        for b in ser.bars:
            by[b.time.astimezone(cal.ET).date()].append(b)
        ds = sorted(by)
        for n, d in enumerate(ds):
            bars = by[d]
            if n < 6 or len(bars) < 70:
                continue
            pc = by[ds[n - 1]][-1].close
            if not (5 <= bars[0].open <= 100) or bars[0].open / pc - 1 < 0.03:
                continue
            first = [by[x][0].volume or 0 for x in ds[max(0, n - 14):n]]
            if not mean(first) or (bars[0].volume or 0) / mean(first) < 2:
                continue
            for setup, (i, e, stop) in signals(bars).items():
                t = bars[i].time.astimezone(cal.ET)
                if t.hour * 60 + t.minute >= 11 * 60 + 30:
                    continue
                risk = 100 * (1 - stop / e)
                if not (0.3 <= risk <= 6):
                    continue
                r = dict(d=d, sym=s, setup=setup)
                for rule in ("close", "time30", "time60", "vwap", "hold"):
                    r[rule] = sim_ny(by, ds, n, bars, i, e, stop, risk, rule) - 0.25
                rows.append(r)
    print("RESULT NY signals", len(rows), flush=True)
    for rule in ("close", "time30", "time60", "vwap", "hold"):
        stats("NY", rows, rule)
    for st in ("orb5", "pullback", "vwap"):
        sub = [r for r in rows if r["setup"] == st]
        for rule in ("close", "hold"):
            stats(f"NY {st}", sub, rule)


def sim_ny(by, ds, n, bars, i, e, stop, risk, rule):
    tgt = e * (1 + 2 * risk / 100)
    vw = vwap(bars)
    for k in range(i, len(bars)):
        b = bars[k]
        if (b.low <= stop) if k > i else (b.close <= stop):
            return 100 * ((min(stop, b.open) if k > i else stop) / e - 1)
        if b.high >= tgt:
            return 100 * (max(tgt, b.open if k > i else tgt) / e - 1)
        now = 100 * (b.close / e - 1)
        mins = 5 * (k - i + 1)
        if rule.startswith("time") and mins == int(rule[4:]) and now <= 0:
            return now
        if rule == "vwap" and k > i and b.close < vw[k]:
            return now
    c = bars[-1].close
    if rule != "hold":
        return 100 * (c / e - 1)
    hi, lo = max(b.high for b in bars), min(b.low for b in bars)
    if not (c > vw[-1] and c > bars[0].high and (hi - lo) and (c - lo) / (hi - lo) >= 0.7):
        return 100 * (c / e - 1)
    day_low, prev = lo, c
    for m in range(n + 1, min(len(ds), n + 6)):
        nb = by[ds[m]]
        if not nb:
            break
        if nb[0].open <= day_low:
            return 100 * (nb[0].open / e - 1)
        for b in nb:
            if b.low <= day_low:
                return 100 * (day_low / e - 1)
        v2 = vwap(nb)
        if nb[-1].close < v2[-1] or nb[-1].close < prev or m == n + 5:
            return 100 * (nb[-1].close / e - 1)
        prev = nb[-1].close
    return 100 * (prev / e - 1)


def main():
    prov = YahooProvider(HttpClient())
    try:
        tase(prov)
    except Exception as e:
        print("RESULT TASE failed", type(e).__name__, str(e)[:200], flush=True)
    ny(prov)


if __name__ == "__main__":
    main()
