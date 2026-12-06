"""Does the earnings surprise predict the next weeks (post-earnings drift)? Real data, causal entry.

Events: nasdaq.com earnings calendar for every session of the last N years (actual EPS, consensus, % surprise).
Entry: the CLOSE of the first full session after the report date (the report and its first-day reaction are
already public, whatever time the company reported). Exit: close 5 / 20 / 60 sessions later.
Returns are measured in excess of SPY, net of a 0.2% round-trip cost. Only companies >= $2B market cap,
price >= $5 and liquid. Results are split into two halves to check the effect is stable.
Survivorship note: delisted companies are missing from price data, which makes every bucket look better.
"""
import argparse
import json
import os
import sys
from datetime import date, timedelta
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.context import H  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.002
HOLDS = (5, 20, 60)


def num(x):
    try:
        x = str(x).replace("$", "").replace(",", "").strip()
        neg = x.startswith("(") and x.endswith(")")
        v = float(x.strip("()"))
        return -v if neg else v
    except (TypeError, ValueError):
        return None


def bucket(s):
    if s is None:
        return None
    if s >= 20:
        return "a. surprise >= +20%"
    if s >= 5:
        return "b. +5% .. +20%"
    if s > -5:
        return "c. -5% .. +5% (in line)"
    if s > -20:
        return "d. -20% .. -5%"
    return "e. <= -20%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=3)
    a = ap.parse_args()
    http = HttpClient()
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=int(365 * a.years))
    days = []
    d = start
    while d <= end - timedelta(days=95):          # leave room for the 60-session exit
        if cal.is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)

    def fetch(day):
        j = json.loads(http.get(f"https://api.nasdaq.com/api/calendar/earnings?date={day}", headers=H, ttl=30 * 86400).decode())
        return (j.get("data") or {}).get("rows") or []

    res = pmap(fetch, days, workers=4)
    events = []
    for day, (ok, rows) in res.items():
        if not ok:
            continue
        for r in rows:
            cap = num(r.get("marketCap"))
            sur = num(r.get("surprise"))
            if not cap or cap < 2e9 or sur is None or num(r.get("eps")) is None:
                continue
            events.append(dict(sym=r["symbol"].strip().upper(), day=day, surprise=sur))
    print(f"calendar days {len(days)} ok {sum(1 for v in res.values() if v[0])}; events {len(events)}", flush=True)

    prov = YahooProvider(HttpClient())
    syms = sorted({e["sym"] for e in events} | {"SPY"})
    pres = pmap(lambda s: prov.daily(s, start - timedelta(days=10), date.today()), syms, workers=8)
    px = {}
    for s, (ok, ser) in pres.items():
        if ok and getattr(ser, "bars", None):
            px[s] = [(b.time.date(), b.close, b.close * b.volume) for b in ser.bars]
    spy = {d: c for d, c, _ in px.get("SPY", [])}
    print(f"prices for {len(px)} of {len(syms)} symbols", flush=True)

    rows = []
    for e in events:
        bars = px.get(e["sym"])
        if not bars:
            continue
        i0 = next((i for i, b in enumerate(bars) if b[0] > e["day"]), None)   # first full session after report
        if i0 is None or i0 + max(HOLDS) >= len(bars):
            continue
        d0, c0, dv0 = bars[i0]
        if c0 < 5 or dv0 < 5e6 or d0 not in spy:
            continue
        out = dict(day=e["day"], b=bucket(e["surprise"]))
        for h in HOLDS:
            d1, c1, _ = bars[i0 + h]
            if d1 not in spy:
                break
            out[h] = (c1 / c0 - 1) - (spy[d1] / spy[d0] - 1) - COST
        else:
            rows.append(out)
    rows.sort(key=lambda r: r["day"])
    half = rows[len(rows) // 2]["day"] if rows else None
    print(f"usable events {len(rows)}; halves split at {half}")
    for name, sel in (("ALL", rows), ("1st half", [r for r in rows if r["day"] < half]),
                      ("2nd half", [r for r in rows if r["day"] >= half])):
        print(f"--- {name}")
        for b in sorted({r["b"] for r in sel}):
            g = [r for r in sel if r["b"] == b]
            parts = []
            for h in HOLDS:
                v = [r[h] for r in g]
                parts.append(f"{h:2d}d avg {100 * mean(v):+5.2f}% med {100 * median(v):+5.2f}% win {100 * sum(x > 0 for x in v) / len(v):4.1f}%")
            print(f"RESULT {name:8s} {b:26s} n={len(g):5d} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
