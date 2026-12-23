"""radar_honest results by point-in-time liquidity (20-day average dollar volume before the day), no fixed list."""
import json, numpy as np, pandas as pd
t = json.load(open("out/radar_taken.json"))
dly = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet", columns=["symbol", "date", "close", "volume"])
ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet", columns=["symbol", "date", "close", "volume"])
nyd = ny.groupby(["symbol", "date"]).agg(close=("close", "last"), volume=("volume", "sum")).reset_index()
d = pd.concat([dly, nyd]).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
d["dv"] = d["close"] * d["volume"]
d["adv"] = d.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
m = d.set_index(["symbol", d["date"].dt.strftime("%Y-%m-%d")])["adv"].to_dict()
for x in t: x["advdv"] = m.get((x["sym"], x["date"]))
res = {}
for lo, hi, lab in ((0, 20e6, "<20M"), (20e6, 100e6, "20-100M"), (100e6, 534e6, "100-534M"), (534e6, 1e14, ">534M (robot top-250)")):
    xs = [x for x in t if x["advdv"] is not None and lo <= x["advdv"] < hi]
    r = np.array([x["R_net"] for x in xs]); s = np.array([x["R_net"] - (0.3 if x["why"] == "stop" else 0) - 2 * (x["R_gross"] - x["R_net"]) for x in xs])
    xs2 = sorted(xs, key=lambda x: x["date"]); h = len(xs2) // 2
    res[lab] = dict(n=len(xs), net=round(float(r.mean()), 3) if len(r) else None,
                    stress=round(float(s.mean()), 3) if len(s) else None,
                    h1=round(float(np.mean([x["R_net"] for x in xs2[:h]])), 3) if h else None,
                    h2=round(float(np.mean([x["R_net"] for x in xs2[h:]])), 3) if h else None)
    print(lab, res[lab])
json.dump(res, open("out/radar_pit.json", "w"), indent=1)
