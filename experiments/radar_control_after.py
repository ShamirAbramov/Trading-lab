"""Control for radar_honest: same taken symbol-days, entry at a random 5-minute bar between minute 15 and 120 at its
open, same stop geometry (1.5 x running ATR below the running high, 0.5%-6%), 2R, same costs. 20 draws."""
import json, random, numpy as np, pandas as pd
from radar_honest import tier
t = json.load(open("out/radar_taken.json"))
sc = pd.read_parquet("/tmp/dl/sc/min5_small_2016_2026.parquet")
ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet")
need = {(x["sym"], x["date"]) for x in t}
ny["d"] = ny["date"].dt.strftime("%Y-%m-%d"); ny = ny[[ (s, d) in need for s, d in zip(ny["symbol"], ny["d"])]]
ny["m"] = (ny["m"] // 5) * 5
ny5 = ny.groupby(["symbol", "d", "m"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                           close=("close", "last")).reset_index()
sc["d"] = sc["date"].dt.strftime("%Y-%m-%d"); sc = sc[[ (s, d) in need for s, d in zip(sc["symbol"], sc["d"])]]
days = {}
for df in (sc, ny5):
    for (s, d), x in df.sort_values("m").groupby(["symbol", "d"]):
        days[(s, d)] = tuple(x[k].to_numpy() for k in ("m", "open", "high", "low", "close"))
def one(b, rnd, m0=15):
    m, o, h, l, c = b
    idx = [i for i in range(1, len(m)) if m0 < m[i] <= max(m0 + 5, 120)]
    if not idx: return None
    i = rnd.choice(idx); px = o[i]; hod = h[:i].max()
    atr = np.mean(h[max(0, i - 12):i] - l[max(0, i - 12):i]) if i >= 3 else px * 0.004
    stop = min(hod - 1.5 * atr, px * 0.995); stop = max(stop, px * 0.94); risk = px - stop; tgt = px + 2 * risk
    ex, exm = c[-1], m[-1] + 5
    for j in range(i + 1, len(m)):
        if l[j] <= stop: ex, exm = min(stop, o[j]), m[j]; break
        if h[j] >= tgt: ex, exm = max(tgt, o[j]), m[j]; break
    cost = px * (tier(m[i]) + 0.0001) + ex * (tier(exm) + 0.0001)
    return (ex - px - cost) / risk
real = np.mean([x["R_net"] for x in t])
means = []
for k in range(20):
    rnd = random.Random(k)
    r = [one(days[(x["sym"], x["date"])], rnd, x["m"]) for x in t if (x["sym"], x["date"]) in days]
    means.append(np.mean([q for q in r if q is not None]))
means = np.array(means)
print(json.dumps(dict(real=round(float(real), 3), random_mean=round(float(means.mean()), 3),
                      random_max=round(float(means.max()), 3), beats=int((real > means).sum()), draws=20,
                      covered=len(days), taken=len(t))))
