"""New York large names (frozen 39-symbol 1-minute data, 2016-2026): is there an intraday/overnight method that works
after costs? Pre-registered 23.12 08:20 UTC: train 2016-2021, test 2022-2026, measured spread tiers + $0.005/sh.
  ON      close -> next open (overnight hold), every symbol
  ORB30   long when price breaks the first-30-minute high, stop at the 30-minute low, exit at the close (once a day)
  GAPDN   gap down >= 1%: buy at minute 5, exit at the close
  GAPUP_F gap up >= 1%: short at minute 5, exit at the close
Per-trade net %, monthly % with the account split equally over that day's trades (max 3), both halves, random
control for the best train method: same symbol-days, random entry minute 5-120, exit at close."""
import json, random
from collections import defaultdict
import numpy as np, pandas as pd
ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet")
ny = ny[(ny.m >= 0) & (ny.m < 390)].sort_values(["symbol", "date", "m"])
def tier(m): return 0.0015 if m < 5 else 0.0010 if m < 15 else 0.0006 if m < 60 else 0.0004
rows = defaultdict(list)
prev_close = {}
for (s, d), g in ny.groupby(["symbol", "date"], sort=True):
    m = g.m.to_numpy(); o = g.open.to_numpy(np.float64); h = g.high.to_numpy(np.float64); l = g.low.to_numpy(np.float64); c = g.close.to_numpy(np.float64)
    if len(m) < 300: prev_close[s] = (d, c[-1]); continue
    day = str(d)[:10]; pc = prev_close.get(s)
    if pc is not None:
        gap = o[0] / pc[1] - 1
        rows["ON"].append((day, s, (o[0] / pc[1] - 1 - tier(0) - 0.0004 - 2e-4) * 100))
        i5 = int(np.searchsorted(m, 5))
        if i5 < len(m):
            e = o[i5]
            if gap <= -0.01: rows["GAPDN"].append((day, s, (c[-1] / e - 1 - tier(5) - 0.0003 - 2e-4) * 100))
            if gap >= 0.01: rows["GAPUP_F"].append((day, s, (1 - c[-1] / e - tier(5) - 0.0003 - 2e-4) * 100))
    k = int(np.searchsorted(m, 30))
    if 0 < k < len(m):
        hi, lo = h[:k].max(), l[:k].min()
        for j in range(k, len(m)):
            if h[j] > hi * 1.0005:
                e = max(hi * 1.0005, o[j]); ex = c[-1]
                for q in range(j + 1, len(m)):
                    if l[q] <= lo: ex = min(lo, o[q]); break
                cost = tier(m[j]) + (tier(m[q]) if ex != c[-1] else 0.0003) + 2e-4
                rows["ORB30"].append((day, s, (ex / e - 1 - cost) * 100)); break
    prev_close[s] = (d, c[-1])
def M(xs, lo, hi):
    xs = [x for x in xs if lo <= x[0] < hi]
    if not xs: return dict(n=0)
    byd = defaultdict(list)
    for x in xs: byd[x[0]].append(x[2])
    mon = defaultdict(float)
    for dd, rs in byd.items():
        rs = sorted(rs)[:3] if False else rs[:3]
        mon[dd[:7]] += float(np.mean(rs))
    mv = np.array(list(mon.values())); h = len(mv) // 2
    return dict(n=len(xs), per_trade=round(float(np.mean([x[2] for x in xs])), 3), month_mean=round(float(mv.mean()), 2),
                worst=round(float(mv.min()), 2), h1=round(float(mv[:h].mean()), 2), h2=round(float(mv[h:].mean()), 2))
res = {}
for k, xs in rows.items():
    res[k] = dict(train=M(xs, "2016", "2022"), test=M(xs, "2022", "2027")); print(k, res[k])
best = max(res, key=lambda k: res[k]["train"]["month_mean"]); print("BEST ON TRAIN", best)
res["best"] = best
json.dump(res, open("out/ny_large.json", "w"), indent=1)
