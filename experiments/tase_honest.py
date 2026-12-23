"""Honest replay of the live Tel Aviv gap method (tradinglab/tase.py) on the frozen TA daily data
(collab research_data/tase_daily, sha256 f5667255...). Implied TA price = last New York close x 250-day median ratio
(prior days only) x USD/ILS of that New York day. Trade at the TA open when 0.75% <= |implied/open - 1| < 4%, toward
the implied price (long below, short above). Exit at the implied price if the day's range reaches it, else at the
close; protective stop 3 x 20-day daily move (2%-8%), and if the day's range crosses the stop the trade counts as
stopped even when the target was also touched (as the live evaluator does, pessimistic). Cost 0.2% round trip.
Skip turnover < ILS 5M. Control: the same days and stocks with a random side (20 draws)."""
import json, random, statistics as st
from collections import defaultdict
import numpy as np, pandas as pd
d = pd.read_csv("/tmp/tase/tase_daily.csv", parse_dates=["date"])
PAIRS = {"FORTY": "FORTY.TA", "TEVA": "TEVA.TA", "NICE": "NICE.TA", "ESLT": "ESLT.TA", "ICL": "ICL.TA", "TSEM": "TSEM.TA",
         "NVMI": "NVMI.TA", "CAMT": "CAMT.TA", "AUDC": "AUDC.TA", "GILT": "GILT.TA", "ALLT": "ALLT.TA", "PERI": "PERI.TA",
         "ORA": "ORA.TA", "ENLT": "ENLT.TA"}
S = {s: g.set_index(g["date"].dt.date).sort_index() for s, g in d.groupby("symbol")}
fx = S["ILS=X"]["close"]
trades = []
for us, ta in PAIRS.items():
    if us not in S or ta not in S: continue
    U, T = S[us], S[ta]
    udays = list(U.index); tdays = list(T.index)
    ratios = []   # (day, ratio) on days both trade
    for day in tdays:
        if day in U.index and day in fx.index and U.loc[day, "close"] and fx.loc[day]:
            ratios.append((day, T.loc[day, "close"] / fx.loc[day] / U.loc[day, "close"]))
    rdays = [r[0] for r in ratios]; rv = [r[1] for r in ratios]
    import bisect
    for i, day in enumerate(tdays):
        if i < 260: continue
        j = bisect.bisect_left(rdays, day)               # ratios strictly before today
        if j < 30: continue
        k = st.median(rv[max(0, j - 250):j])
        ui = bisect.bisect_left(udays, day) - 1           # last NY session before the TA day
        if ui < 0: continue
        ud = udays[ui]
        if (day - ud).days > 4: continue                  # stale NY close
        f = fx.get(ud)
        if f is None or not f: continue
        implied = U.loc[ud, "close"] * k * f
        row = T.loc[day]; o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        if not (o and o > 0): continue
        unit = 100.0 if k > 20 else 1.0
        past = T.iloc[i - 20:i]
        turnover = float(np.median(past["close"] * past["volume"] / unit))
        if turnover < 5e6: continue
        rets = past["close"].pct_change().abs().dropna()
        vol = float(rets.mean() * 100) if len(rets) else 2.0
        stop = min(max(3 * vol, 2.0), 8.0)
        gap = 100 * (implied / o - 1)
        if not (0.75 <= abs(gap) < 4.0): continue
        long = gap > 0
        hit = (h >= implied) if long else (l <= implied)
        ret = (abs(gap) if hit else (100 * (c / o - 1) * (1 if long else -1)))
        stopped = (l <= o * (1 - stop / 100)) if long else (h >= o * (1 + stop / 100))
        if stopped: ret = -stop
        # control: opposite side, same day
        anti = -(100 * (c / o - 1) * (1 if long else -1))
        trades.append(dict(day=str(day), sym=us, long=bool(long), gap=gap, ret=ret - 0.2, close_ret=100 * (c / o - 1) * (1 if long else -1) - 0.2,
                           anti=anti - 0.2, stopped=bool(stopped), hit=bool(hit), o=o, c=c, h=h, l=l, stop=stop))
def stats(xs, lab, key="ret"):
    r = np.array([x[key] for x in xs]); xs2 = sorted(xs, key=lambda x: x["day"]); hh = len(xs2) // 2
    o = dict(n=len(xs), mean=round(float(r.mean()), 3), win=round(float((r > 0).mean() * 100), 1),
             h1=round(float(np.mean([x[key] for x in xs2[:hh]])), 3), h2=round(float(np.mean([x[key] for x in xs2[hh:]])), 3))
    print(lab, o); return o
res = {}
res["all"] = stats(trades, "all 2008-2026")
res["test_2023_26"] = stats([t for t in trades if t["day"] >= "2023-01-01"], "test 2023-2026 (params tuned before)")
res["close_exit_test"] = stats([t for t in trades if t["day"] >= "2023-01-01"], "test, close exit only", "close_ret")
for y in range(2016, 2027):
    res[str(y)] = stats([t for t in trades if t["day"][:4] == str(y)], f"year {y}")
# random-side control on test
te = [t for t in trades if t["day"] >= "2023-01-01"]
means = []
for seed in range(20):
    rnd = random.Random(seed); rs = []
    for t in te:
        lg = rnd.random() < 0.5
        o, h, l, c, stop = t["o"], t["h"], t["l"], t["c"], t["stop"]
        r = 100 * (c / o - 1) * (1 if lg else -1)
        if (l <= o * (1 - stop / 100)) if lg else (h >= o * (1 + stop / 100)): r = -stop
        rs.append(r - 0.2)
    means.append(np.mean(rs))
res["random_side_test"] = dict(mean=round(float(np.mean(means)), 3), max=round(float(np.max(means)), 3),
                               beats=int(sum(res["test_2023_26"]["mean"] > m for m in means)))
print("random side", res["random_side_test"])
# per month, one account: each trade at the live size rule approx (half the account / trades that day, risk-capped) -> use 1/n of account, max 50%
byday = defaultdict(list)
for t in te: byday[t["day"]].append(t)
mon = defaultdict(float)
for dd, ts in byday.items():
    w = min(0.5, 1.0 / len(ts))
    mon[dd[:7]] += sum(w * t["ret"] for t in ts)
mv = np.array(list(mon.values()))
res["monthly_test"] = dict(mon)
res["months_test"] = dict(n=len(mv), mean=round(float(mv.mean()), 2), median=round(float(np.median(mv)), 2),
                          worst=round(float(mv.min()), 2), pos=round(float((mv > 0).mean() * 100), 1))
print("months (whole account per day, max half per stock)", res["months_test"])
json.dump(res, open("out/tase_honest.json", "w"), indent=1)
