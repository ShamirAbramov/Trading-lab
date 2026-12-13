"""Tel Aviv gap trade: is open -> close the best exit, or does taking profit when the gap closes (or a stop) do better?

Last ~58 sessions (Yahoo keeps 60 days of 5-minute bars). Same signal as the live robot: implied = last New York close
x ratio (median of 250 days) x USD/ILS; trade when the Tel Aviv open is 1%..15% away from it; liquid names only
(median 20-day turnover >= ₪5M). Entry at the day's first 5-minute open. 0.2% round-trip cost on every variant.
Read-only research: prints a table, writes out/tase_exits.json, trades nothing.
"""
import json
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, median
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import MAX_GAP, MIN_TURNOVER_ILS, PAIRS, THRESHOLD, ratio  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
COST = 0.2


def sim(bars, entry, long, target=None, stop_pct=None):
    """Return % (before cost) for one day: exit at target / stop on the 5-minute bars, else at the last close."""
    sgn = 1 if long else -1
    for b in bars:
        if stop_pct is not None:
            lvl = entry * (1 - sgn * stop_pct / 100)
            if (long and b.low <= lvl) or (not long and b.high >= lvl):
                return -stop_pct
        if target is not None and ((long and b.high >= target) or (not long and b.low <= target)):
            return sgn * 100 * (target / entry - 1)
    return sgn * 100 * (bars[-1].close / entry - 1)


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    daily = pmap(lambda s: prov.daily(s, end - timedelta(days=420), end).bars, syms, workers=6)
    intra = pmap(lambda s: prov.intraday(s, "5m", 59).bars, list(PAIRS.values()), workers=6)
    D = {s: r for s, (ok, r) in daily.items() if ok}
    fx = {b.time.date(): b.close for b in D.get("ILS=X", [])}
    variants = {"open->close": {}, "TP at implied": {}, "TP half gap": {}, "stop 1.5%": {}, "TP implied + stop 1.5%": {},
                "stop 3%": {}, "daily open->close": {}}
    rows = []
    for us, ta in PAIRS.items():
        U, T = D.get(us), D.get(ta)
        ok, IB = intra.get(ta, (False, None))
        if not U or not T or not ok or not IB:
            print("skip", us, "no data", flush=True)
            continue
        by_day = defaultdict(list)
        for b in IB:
            by_day[b.time.astimezone(IL).date()].append(b)
        ud = [b.time.date() for b in U]
        for d, bars in sorted(by_day.items()):
            past_t = [b for b in T if b.time.date() < d]
            k = ratio([b for b in U if b.time.date() < d], past_t, [b for b in D["ILS=X"] if b.time.date() < d])
            prev_us = [x for x in ud if x < d]
            if not k or not prev_us or len(past_t) < 20:
                continue
            pu = prev_us[-1]
            if (d - pu).days > 4 or pu not in fx:
                continue
            unit = 100.0 if k > 20 else 1.0
            if median(b.close * b.volume / unit for b in past_t[-20:]) < MIN_TURNOVER_ILS:
                continue
            uc = next(b.close for b in U if b.time.date() == pu)
            implied = uc * k * fx[pu]
            o = bars[0].open
            if not o:
                continue
            diff = 100 * (implied / o - 1)
            if not (THRESHOLD <= abs(diff) < MAX_GAP):
                continue
            long = diff > 0
            half = o + (implied - o) / 2
            r = {"open->close": sim(bars, o, long), "TP at implied": sim(bars, o, long, target=implied),
                 "TP half gap": sim(bars, o, long, target=half), "stop 1.5%": sim(bars, o, long, stop_pct=1.5),
                 "TP implied + stop 1.5%": sim(bars, o, long, target=implied, stop_pct=1.5),
                 "stop 3%": sim(bars, o, long, stop_pct=3.0)}
            db = next((b for b in T if b.time.date() == d), None)          # the daily bar's open/close, as the evening scoring uses
            if db and db.open:
                dd = 100 * (implied / db.open - 1)
                r["daily open->close"] = (1 if dd > 0 else -1) * 100 * (db.close / db.open - 1) if THRESHOLD <= abs(dd) < MAX_GAP else None
            rows.append(dict(sym=us, day=d.isoformat(), long=long, gap=round(diff, 2),
                             **{k_: (round(v - COST, 3) if v is not None else None) for k_, v in r.items()}))
    rows.sort(key=lambda x: x["day"])
    days = sorted({r["day"] for r in rows})
    mid = days[len(days) // 2] if days else ""
    out = {}
    print(f"RESULT signals={len(rows)} days={len(days)} {days[0] if days else ''}..{days[-1] if days else ''}", flush=True)
    for v in variants:
        xs = [r[v] for r in rows if r.get(v) is not None]
        a = [r[v] for r in rows if r.get(v) is not None and r["day"] < mid]
        b = [r[v] for r in rows if r.get(v) is not None and r["day"] >= mid]
        if not xs:
            continue
        out[v] = dict(n=len(xs), avg=round(mean(xs), 3), win=round(100 * sum(x > 0 for x in xs) / len(xs), 1),
                      half1=round(mean(a), 3) if a else None, half2=round(mean(b), 3) if b else None)
        print("RESULT", v, out[v], flush=True)
    for sym in sorted({r["sym"] for r in rows}):
        xs = [r["open->close"] for r in rows if r["sym"] == sym]
        hx = [r["TP half gap"] for r in rows if r["sym"] == sym]
        print("RESULT sym", sym, len(xs), round(mean(xs), 3), "half-gap", round(mean(hx), 3), flush=True)
    for side in (True, False):
        xs = [r["open->close"] for r in rows if r["long"] == side]
        if xs:
            print("RESULT side", "long" if side else "short", len(xs), round(mean(xs), 3), flush=True)
    os.makedirs("out", exist_ok=True)
    json.dump(dict(summary=out, rows=rows), open("out/tase_exits.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
