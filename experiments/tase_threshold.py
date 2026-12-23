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
        if not (0.5 <= abs(gap) < 15.0): continue
        long = gap > 0
        hit = (h >= implied) if long else (l <= implied)
        ret = (abs(gap) if hit else (100 * (c / o - 1) * (1 if long else -1)))
        stopped = (l <= o * (1 - stop / 100)) if long else (h >= o * (1 + stop / 100))
        if stopped: ret = -stop
        # control: opposite side, same day
        anti = -(100 * (c / o - 1) * (1 if long else -1))
        trades.append(dict(day=str(day), sym=us, long=bool(long), gap=gap, ret=ret - 0.2, close_ret=100 * (c / o - 1) * (1 if long else -1) - 0.2,
                           anti=anti - 0.2, stopped=bool(stopped), hit=bool(hit), o=o, c=c, h=h, l=l, stop=stop))

def M(xs):
    r = np.array([x["ret"] for x in xs]) if xs else np.array([0.0])
    xs2 = sorted(xs, key=lambda x: x["day"]); hh = len(xs2) // 2
    return dict(n=len(xs), mean=round(float(r.mean()), 3), h1=round(float(np.mean([x["ret"] for x in xs2[:hh]])), 3) if hh else None,
                h2=round(float(np.mean([x["ret"] for x in xs2[hh:]])), 3) if hh else None)
grid = {}
for lo in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
    for hi in (4.0, 6.0, 10.0):
        if hi <= lo: continue
        sel = [t for t in trades if lo <= abs(t["gap"]) < hi]
        tr = [t for t in sel if "2016-01-01" <= t["day"] < "2023-01-01"]
        grid[(lo, hi)] = (M(tr), sel)
        print("TRAIN", lo, hi, grid[(lo, hi)][0])
ok = {k: v for k, v in grid.items() if v[0]["n"] >= 300}
best = max(ok, key=lambda k: ok[k][0]["mean"])
print("BEST TRAIN", best)
res = {}
for name, k in (("best", best), ("live", (0.75, 4.0))):
    te = [t for t in grid[k][1] if t["day"] >= "2023-01-01"]
    m = M(te)
    means = []
    for seed in range(20):
        rnd = random.Random(seed); rs = []
        for t in te:
            lg = rnd.random() < 0.5; o, h, l, c, stop = t["o"], t["h"], t["l"], t["c"], t["stop"]
            r = 100 * (c / o - 1) * (1 if lg else -1)
            if (l <= o * (1 - stop / 100)) if lg else (h >= o * (1 + stop / 100)): r = -stop
            rs.append(r - 0.2)
        means.append(np.mean(rs))
    m["random"] = round(float(np.mean(means)), 3); m["beats"] = int(sum(m["mean"] > x for x in means))
    m["cost_x2"] = round(float(np.mean([t["ret"] - 0.2 for t in te])), 3) if te else None
    byday = defaultdict(list)
    for t in te: byday[t["day"]].append(t)
    mon = defaultdict(float)
    for dd, ts in byday.items():
        w = min(0.5, 1.0 / len(ts)); mon[dd[:7]] += sum(w * t["ret"] for t in ts)
    mv = np.array(list(mon.values())) if mon else np.array([0.0])
    m["months"] = dict(n=len(mon), mean=round(float(mv.mean()), 2), median=round(float(np.median(mv)), 2), worst=round(float(mv.min()), 2))
    m["by_year"] = {y: M([t for t in te if t["day"][:4] == y])["mean"] for y in ("2023", "2024", "2025", "2026")}
    m["trades_per_month"] = round(len(te) / 48, 1)
    res[name] = dict(key=list(k), test=m); print("TEST", name, k, m)
json.dump(res, open("out/tase_threshold.json", "w"), indent=1)
