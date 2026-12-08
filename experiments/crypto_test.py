"""Do our two working ideas carry over to crypto? Real data from Coinbase (free public candles), net of costs.

1. MOMENTUM (cross-sectional): every week buy the 5 of ~20 large coins with the best 4-week return, hold one week.
   Variants: 4-week / 12-week lookback; with and without a BTC trend filter (only invested when BTC > its 50-day avg).
   Compared with holding BTC. Cost 0.2% per unit of turnover (exchange fee + spread). Halves split by date.
2. BREAKOUT DAY (intraday, 15-minute candles, last 12 months): a coin makes a new high of the UTC day, is up >= 3%
   on the day, above the day's VWAP, with volume above its usual for that time of day; buy at the break, stop
   1.5 x 15-min ATR below the level (max 8%), target 2R, else sell at 23:45 UTC. ALL breakouts vs ANY (only after a
   breakout of ANY coin already closed as a winner that day). Cost 0.2% round trip.
"""
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402

UTC = timezone.utc
COINS = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC", "BCH", "UNI", "ATOM", "XLM",
         "ETC", "FIL", "AAVE", "NEAR", "ALGO", "SHIB", "HBAR", "ICP", "APT", "ARB"]
H = {"User-Agent": "Mozilla/5.0 trading-lab research", "Accept": "application/json"}
http = HttpClient()


def candles(coin, gran, start, end):
    """Coinbase Exchange candles: [time, low, high, open, close, volume], max 300 per request, newest first."""
    out, t = {}, start
    step = timedelta(seconds=gran * 300)
    while t < end:
        t2 = min(end, t + step)
        url = (f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity={gran}"
               f"&start={t.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={t2.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        for attempt in range(3):
            try:
                rows = json.loads(http.get(url, headers=H, ttl=7 * 86400).decode())
                break
            except Exception as e:
                rows = None
                time.sleep(1 + attempt)
        if isinstance(rows, list):
            for r in rows:
                out[r[0]] = dict(t=datetime.fromtimestamp(r[0], UTC), low=r[1], high=r[2], open=r[3], close=r[4], vol=r[5])
        t = t2
    return [out[k] for k in sorted(out)]


def momentum():
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=5 * 365)
    res = pmap(lambda c: candles(c, 86400, start, end), COINS, workers=4)
    C = {c: {b["t"].date(): b["close"] for b in v} for c, (ok, v) in res.items() if ok and v}
    print("daily coins:", {c: len(v) for c, v in C.items()}, flush=True)
    btc = C["BTC"]
    days = sorted(btc)
    weeks = [i for i in range(90, len(days) - 7, 7)]
    for look in (28, 84):
        for filt in (False, True):
            rr, held = [], set()
            for i in weeks:
                d0, d1 = days[i], days[i + 7]
                if filt:
                    ma = mean(btc[days[k]] for k in range(i - 49, i + 1))
                    if btc[d0] < ma:
                        rr.append((d0, -0.002 * (1 if held else 0)))
                        held = set()
                        continue
                cand = []
                for c, s in C.items():
                    a, b = s.get(days[i - look]), s.get(d0)
                    if a and b and s.get(d1):
                        cand.append((b / a - 1, c))
                cand.sort(reverse=True)
                pick = [c for _, c in cand[:5]]
                if not pick:
                    rr.append((d0, 0.0))
                    continue
                r = mean(C[c][d1] / C[c][d0] - 1 for c in pick)
                turn = len(set(pick) ^ held) / (2 * len(pick))
                rr.append((d0, r - 0.002 * 2 * turn))
                held = set(pick)
            report(f"MOM {look // 7}w top5{' +BTC trend' if filt else ''}", rr)
    rr = [(days[i], btc[days[i + 7]] / btc[days[i]] - 1) for i in weeks]
    report("BTC hold", rr)


def report(name, rr):
    eq, peak, mdd = 1.0, 1.0, 0.0
    for _, r in rr:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    yrs = len(rr) / 52
    cagr = eq ** (1 / yrs) - 1 if eq > 0 else -1
    h = len(rr) // 2
    c = lambda x: (eq_of(x) ** (52 / len(x)) - 1) if x else 0
    sh = mean(r for _, r in rr) / pstdev([r for _, r in rr]) * 52 ** .5 if len(rr) > 2 else 0
    print(f"RESULT {name:22s} {rr[0][0]}..{rr[-1][0]} CAGR {100 * cagr:+7.1f}% maxDD {100 * mdd:6.1f}% Sharpe {sh:4.2f} "
          f"| 1st half {100 * c(rr[:h]):+7.1f}% 2nd half {100 * c(rr[h:]):+7.1f}%", flush=True)


def eq_of(x):
    e = 1.0
    for _, r in x:
        e *= 1 + r
    return e


def breakouts():
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=365)
    res = pmap(lambda c: candles(c, 900, start, end), COINS, workers=4)
    B = {c: v for c, (ok, v) in res.items() if ok and len(v) > 5000}
    print("15m coins:", {c: len(v) for c, v in B.items()}, flush=True)
    trades = []
    for c, bars in B.items():
        by = defaultdict(list)
        for b in bars:
            by[b["t"].date()].append(b)
        days = sorted(by)
        # usual volume by 15-minute slot (trailing 20 days)
        for di, d in enumerate(days):
            if di < 21:
                continue
            day = by[d]
            if len(day) < 90:
                continue
            prev_close = by[days[di - 1]][-1]["close"]
            slot_vol = defaultdict(list)
            for dd in days[di - 20:di]:
                for k, b in enumerate(by[dd]):
                    slot_vol[k].append(b["vol"])
            used, pv, v, cum_vol, cum_usual = set(), 0.0, 0.0, 0.0, 0.0
            hod = day[0]["high"]
            trs = []
            for i, b in enumerate(day):
                if i >= 4 and b["high"] > hod * 1.001:
                    level = hod
                    atr = mean(trs[-14:]) if trs else level * 0.005
                    vw = pv / v if v else level
                    up = 100 * (level / prev_close - 1)
                    rvol = cum_vol / cum_usual if cum_usual else 0
                    if up >= 3 and level > vw and rvol >= 1.5 and round(level, 6) not in used:
                        used.add(round(level, 6))
                        e = max(level * 1.001, b["open"])
                        stop = max(min(level - 1.5 * atr, e * 0.995), e * 0.92)
                        risk = e - stop
                        if risk > 0:
                            tgt = e + 2 * risk
                            out, et = None, None
                            if b["low"] <= stop:
                                out, et = stop, b["t"]
                            else:
                                for x in day[i + 1:]:
                                    if x["low"] <= stop:
                                        out, et = stop, x["t"]
                                        break
                                    if x["high"] >= tgt:
                                        out, et = tgt, x["t"]
                                        break
                                if out is None:
                                    out, et = day[-1]["close"], day[-1]["t"]
                            R = ((out - e) - 0.002 * e) / risk
                            trades.append(dict(coin=c, day=d, t=b["t"], exit_t=et + timedelta(minutes=15), R=R))
                hod = max(hod, b["high"])
                pv += (b["high"] + b["low"] + b["close"]) / 3 * b["vol"]
                v += b["vol"]
                cum_vol += b["vol"]
                cum_usual += mean(slot_vol[i]) if slot_vol.get(i) else 0
                if i:
                    trs.append(max(b["high"], day[i - 1]["close"]) - min(b["low"], day[i - 1]["close"]))
    byday = defaultdict(list)
    for t in trades:
        byday[t["day"]].append(t)
    days = sorted(byday)
    mid = days[len(days) // 2] if days else None
    for name, rule in (("ALL", lambda done: True), ("ANY (already a winner today)", lambda done: any(u["R"] > 0 for u in done))):
        sel = []
        for d, v in byday.items():
            for t in v:
                done = [u for u in v if u["exit_t"] <= t["t"]]
                if rule(done):
                    sel.append(t)
        if not sel:
            print(f"RESULT BREAKOUT {name} n=0", flush=True)
            continue
        r = [t["R"] for t in sel]
        h1 = [t["R"] for t in sel if t["day"] < mid]
        h2 = [t["R"] for t in sel if t["day"] >= mid]
        print(f"RESULT BREAKOUT {name:30s} n={len(r):4d} meanR {mean(r):+.3f} win {100 * sum(x > 0 for x in r) / len(r):4.1f}% "
              f"ILS@500 {500 * sum(r):+8.0f} | 1st {mean(h1) if h1 else 0:+.3f} ({len(h1)}) 2nd {mean(h2) if h2 else 0:+.3f} ({len(h2)})", flush=True)


if __name__ == "__main__":
    for f in (momentum, breakouts):
        try:
            f()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"RESULT {f.__name__} failed: {type(e).__name__}: {e}", flush=True)
