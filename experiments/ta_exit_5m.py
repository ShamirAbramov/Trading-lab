"""Tel Aviv exits on real 5-minute bars (owner 29.12 "היינו יכולים לצאת ברווחים גדולים יותר"). PRE-REGISTERED 29.12 18:20Z
before running. Same entries for every variant, live rules as far as daily+5m data allow:
  pairs   today's dual-listed roster pairs (tase.dual_pairs); ratio k = median of the 250 sessions before the day
  signal  implied = last NY close before the day x k x last USD/ILS close before the day; open = first 10:00+ bar
          with volume; trade 0.75% <= |implied/open - 1| < 4%; 20-day turnover >= ILS 5M; the 2 biggest gaps a day
  entry   open of the 10:20 bar (the live late fill); stop 3 x vol20 (2%..8%), taken first inside a bar
Exit variants:
  A  live: NY price, stop, or a 5-min close on the wrong side of VWAP from the 10:15 bar on, else the day's last bar
  B  NY price or stop, else the last bar (no VWAP exit)
  C  stop, else the last bar (no target, no VWAP)
  D  NY price or stop, plus a trailing stop: after the best close is >= +1%, out when a close falls to half of the gain
  E  as A but the VWAP rule only from the 12:00 bar
Costs 0.2% and 0.3% round trip. Sizing for the money view: ILS 3,000 a trade. Window: Yahoo's ~59 sessions of 5m bars.
Limits: ~59 sessions only, today's pair list, no "negative record" skip; read-only research."""
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import median, pstdev
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
yp = YahooProvider(HttpClient())
end = date.today()
roster = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_tase_roster.json")))["symbols"]
pairs = tase.dual_pairs(yp, roster, end)
print("PAIRS", len(pairs), sorted(pairs), flush=True)
fx = {b.time.date(): b.close for b in yp.daily("ILS=X", end - timedelta(days=500), end).bars}
fxd = sorted(fx)


def before(days, d):
    xs = [x for x in days if x < d]
    return xs[-1] if xs else None


sig = []
for us, ta in pairs.items():
    try:
        U = {b.time.date(): b.close for b in yp.daily(us, end - timedelta(days=500), end).bars}
        T = yp.daily(ta, end - timedelta(days=500), end).bars
        m5 = yp.intraday(ta, "5m", 59).bars
    except Exception as e:
        print("SKIP", ta, e, flush=True)
        continue
    ud = sorted(U)
    Td = [b.time.date() for b in T]
    rat = [(b.time.date(), b.close / (U[b.time.date()] * fx[b.time.date()])) for b in T
           if b.time.date() in U and b.time.date() in fx and U[b.time.date()] and b.close]
    byday = defaultdict(list)
    for b in m5:
        t = b.time.astimezone(IL)
        if (t.hour, t.minute) >= (10, 0) and t.minute % 5 == 0:
            byday[t.date()].append(b)
    for d, bars in byday.items():
        bars.sort(key=lambda b: b.time)
        rs = [r for x, r in rat if x < d][-250:]
        if len(rs) < 200:
            continue
        k = median(rs)
        u0, f0 = before(ud, d), before(fxd, d)
        if u0 is None or f0 is None or (d - u0).days > 4:
            continue
        implied = U[u0] * k * fx[f0]
        b0 = next((b for b in bars if b.volume), None)
        if b0 is None:
            continue
        gap = 100 * (implied / b0.open - 1)
        if not 0.75 <= abs(gap) < 4.0:
            continue
        prev = [b for b in T if b.time.date() < d]
        unit = 100.0 if k > 20 else 1.0
        if len(prev) < 21 or median(b.close * b.volume / unit for b in prev[-20:]) < tase.MIN_TURNOVER_ILS:
            continue
        c = [b.close for b in prev[-21:]]
        vol = pstdev([100 * (c[i] / c[i - 1] - 1) for i in range(1, len(c))])
        stop = min(8.0, max(2.0, 3 * vol))
        sig.append(dict(d=d, sym=us, gap=gap, implied=implied, bars=bars, stop=stop))
print("SIGNALS", len(sig), flush=True)

byd = defaultdict(list)
for s in sig:
    byd[s["d"]].append(s)
taken = []
for d, xs in byd.items():
    taken += sorted(xs, key=lambda s: -abs(s["gap"]))[:2]


ENTRY_AT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ENTRY_AT", "10:20")   # 29.12 delay check: "10:00" = the open itself, "10:05", "10:10"


def simulate(s, v):
    bars = s["bars"]
    k0 = next((i for i, b in enumerate(bars) if b.time.astimezone(IL).strftime("%H:%M") >= ENTRY_AT), None)
    if k0 is None:
        return None
    e = bars[k0].open
    sg = 1 if s["gap"] > 0 else -1
    tgt, stp = s["implied"], e * (1 - sg * s["stop"] / 100)
    pv = vv = 0.0
    best = 0.0
    for i, b in enumerate(bars):
        pv += (b.high + b.low + b.close) / 3 * (b.volume or 0)
        vv += b.volume or 0
        if i < k0:
            continue
        adverse = (b.low <= stp) if sg > 0 else (b.high >= stp)
        if adverse:
            return -s["stop"]
        if v != "C" and ((b.high >= tgt) if sg > 0 else (b.low <= tgt)):
            return 100 * sg * (tgt / e - 1)
        r = 100 * sg * (b.close / e - 1)
        hm = b.time.astimezone(IL).strftime("%H:%M")
        vw_from = "10:15" if v == "A" else ("12:00" if v == "E" else None)
        if vw_from and hm >= vw_from and vv and (b.close - pv / vv) * sg < 0:
            return r
        if v == "D":
            best = max(best, r)
            if best >= 1.0 and r <= best / 2:
                return r
    return 100 * sg * (bars[-1].close / e - 1)


res = {}
for v in "ABCDE":
    rows = [(s["d"], simulate(s, v)) for s in taken]
    rows = [(d, r) for d, r in rows if r is not None]
    for cost in (0.2, 0.3):
        net = [(d, r - cost) for d, r in rows]
        mon = defaultdict(float)
        day = defaultdict(float)
        for d, r in net:
            mon[d.strftime("%Y-%m")] += 30 * r            # ILS at 3,000 a trade
            day[d] += 30 * r
        eq, peak, dd = 0.0, 0.0, 0.0
        for d in sorted(day):
            eq += day[d]
            peak = max(peak, eq)
            dd = min(dd, eq - peak)
        rr = [r for _, r in net]
        res[f"{v}_cost{cost}"] = dict(n=len(rr), per_trade=round(sum(rr) / len(rr), 3) if rr else None,
                                      win=round(100 * sum(r > 0 for r in rr) / len(rr)) if rr else None,
                                      total_ils=round(sum(day.values())), worst_day_ils=round(min(day.values())) if day else None,
                                      max_dd_ils=round(dd), by_month_ils={k: round(x) for k, x in sorted(mon.items())})
print("EXIT_JSON", ENTRY_AT, json.dumps(res), flush=True)
print("DAYS", len({s["d"] for s in taken}), "first", str(min(s["d"] for s in taken)), "last", str(max(s["d"] for s in taken)))
