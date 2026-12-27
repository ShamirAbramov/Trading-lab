"""Tel Aviv dual-listing gap method on 10 years of daily bars (owner 27.12 "למה אתה לא עובד על משהו מועיל במקביל").
PRE-REGISTERED, the live rules as they stand from 28.12, nothing tuned here:
  pairs     every share of today's Tel Aviv roster (lab/tase_universe.json, copied to data_tase_roster.json) with the same
            ticker in New York whose TA/(US x USDILS) ratio stayed within 10% of its 250-day median on >=95% of days,
            judged once a month on the 250+ sessions BEFORE that month (as tase.dual_pairs, point in time);
  signal    on Tel Aviv day d: implied = last New York close before d x k x last USD/ILS close before d, k = median ratio
            of the 250 sessions before d; gap = implied / TA open - 1; trade 0.75% <= |gap| < 4% (tase.gap_range),
            20-day median turnover >= ILS 5M; long if implied above the open, else short; at most the 2 biggest gaps a day
            (robot.DAILY_ENTRY_CAP);
  exit      at the implied price if the day's range reached it, else the close; protective stop 3 x the 20-day move
            (2%..8%), taken first if the day's adverse range reached it (pessimistic on daily bars);
  cost      0.2% round trip (as the robot) and 0.4% as stress.
  money     each trade 15% of the account (ILS 3,000 of 20,000); month = sum of its trades x 0.15.
Survivorship: the roster is today's. Yahoo daily .TA opens are the opening auction. Read-only research."""
import json
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import median, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
START, END = date(2014, 6, 1), date.today()
MIN_GAP, MAX_GAP, STOP_K, STOP_MIN, STOP_MAX, TURN, CAP, W = 0.75, 4.0, 3.0, 2.0, 8.0, 5e6, 2, 0.15
yp = YahooProvider(HttpClient())


def bars(sym):
    try:
        return [b for b in yp.daily(sym, START, END).bars if b.close and b.close > 0]
    except Exception:
        return []


roster = json.load(open(os.path.join(HERE, "data_tase_roster.json")))["symbols"]
FX = {b.time.date(): b.close for b in bars("ILS=X")}
fxd = sorted(FX)
data = {}
for ta in roster:
    if not ta.endswith(".TA"):
        continue
    u = bars(ta[:-3])
    if len(u) < 400:
        continue
    t = bars(ta)
    if len(t) < 400:
        continue
    data[ta[:-3]] = (u, t)
print("PAIRS_CANDIDATES", len(data), sorted(data), flush=True)


def last_before(days, d):
    lo, hi = 0, len(days)
    while lo < hi:
        m = (lo + hi) // 2
        if days[m] < d:
            lo = m + 1
        else:
            hi = m
    return days[lo - 1] if lo else None


trades = []
for us, (u, t) in data.items():
    U = {b.time.date(): b.close for b in u}
    ud = sorted(U)
    ratios = []                       # (ta day, ratio, unit-free)
    for b in t:
        d = b.time.date()
        if d in U and d in FX:
            ratios.append((d, b.close / (U[d] * FX[d])))
    if len(ratios) < 300:
        continue
    unit = 100.0 if median(r for _, r in ratios) > 20 else 1.0
    rd = [d for d, _ in ratios]
    rv = [r / unit for _, r in ratios]
    ok_month = {}
    for i, b in enumerate(t):
        d = b.time.date()
        if i < 270:
            continue
        mkey = (d.year, d.month)
        if mkey not in ok_month:                       # pair eligibility, judged on data before this month
            j = sum(1 for x in rd if x < date(d.year, d.month, 1))
            hist = rv[:j]
            if len(hist) < 300 or not 0.5 < median(hist) < 2.0:
                ok_month[mkey] = False
            else:
                okk = [abs(hist[k] / median(hist[k - 250:k + 1]) - 1) < 0.10 for k in range(250, len(hist))]
                ok_month[mkey] = bool(okk) and sum(okk) / len(okk) >= 0.95
        if not ok_month[mkey] or not b.open or b.open <= 0:
            continue
        j = sum(1 for x in rd if x < d)
        if j < 250:
            continue
        k = median(rv[j - 250:j]) * unit
        ud0, fd0 = last_before(ud, d), last_before(fxd, d)
        if ud0 is None or fd0 is None or (d - ud0).days > 4:
            continue
        implied = U[ud0] * k * FX[fd0]
        gap = 100 * (implied / b.open - 1)
        if not MIN_GAP <= abs(gap) < MAX_GAP:
            continue
        prev = t[max(0, i - 20):i]
        turn = median(x.close * x.volume / unit for x in prev) if prev else 0
        if turn < TURN:
            continue
        c = [x.close for x in t[i - 21:i]]
        vol = pstdev([100 * (c[q] / c[q - 1] - 1) for q in range(1, len(c))]) if len(c) > 10 else 2.5
        stop = min(STOP_MAX, max(STOP_MIN, STOP_K * vol))
        s = 1 if gap > 0 else -1
        adverse = -s * 100 * ((b.low if s > 0 else b.high) / b.open - 1)
        hit = b.high >= implied if s > 0 else b.low <= implied
        ret = -stop if adverse >= stop else s * 100 * ((implied if hit else b.close) / b.open - 1)
        trades.append(dict(day=d.isoformat(), sym=us, gap=round(gap, 2), long=s > 0, ret=round(ret, 3)))

by_day = defaultdict(list)
for x in trades:
    by_day[x["day"]].append(x)
taken = []
for d, xs in by_day.items():
    taken += sorted(xs, key=lambda x: -abs(x["gap"]))[:CAP]
taken.sort(key=lambda x: x["day"])
taken_long = []                                     # long-only as the robot would run it: the cap fills with longs
for d, xs in by_day.items():
    taken_long += sorted([x for x in xs if x["long"]], key=lambda x: -abs(x["gap"]))[:CAP]
taken_long.sort(key=lambda x: x["day"])


def summary(xs, cost):
    if not xs:
        return dict(n=0)
    r = [x["ret"] - cost for x in xs]
    mon = defaultdict(float)
    for x, v in zip(xs, r):
        mon[x["day"][:7]] += W * v
    m = list(mon.values())
    return dict(n=len(r), per_trade=round(sum(r) / len(r), 3), win=round(100 * sum(v > 0 for v in r) / len(r)),
                month_avg=round(sum(m) / len(m), 2), worst_month=round(min(m), 2), months=len(m))


out = {}
def maxdd(xs, cost):
    eq, peak, dd = 1.0, 1.0, 0.0
    for x in xs:
        eq *= 1 + W * (x["ret"] - cost) / 100
        peak = max(peak, eq)
        dd = min(dd, eq / peak - 1)
    return round(100 * dd, 1)


for cost in (0.2, 0.3, 0.4):
    for side in ("both", "long", "long_cap"):
        xs = taken_long if side == "long_cap" else [x for x in taken if side == "both" or x["long"]]
        key = f"cost{cost}_{side}"
        out[key] = dict(all=summary(xs, cost), train=summary([x for x in xs if x["day"] < "2022"], cost),
                        test=summary([x for x in xs if x["day"] >= "2022"], cost),
                        dd_train=maxdd([x for x in xs if x["day"] < "2022"], cost),
                        dd_test=maxdd([x for x in xs if x["day"] >= "2022"], cost),
                        by_year={y: summary([x for x in xs if x["day"][:4] == y], cost)
                                 for y in sorted({x["day"][:4] for x in xs})})
        print("TA_JSON", json.dumps({key: out[key]}), flush=True)
os.makedirs("out", exist_ok=True)
json.dump(dict(results=out, n_pairs=len(data), trades=taken[-50:]), open("out/ta_long_daily.json", "w"), indent=1)
