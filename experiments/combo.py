"""Books together, test period 2023-01..2026-11, monthly % of each book's own ILS 20,000 (equal capital):
crypto limit with the BTC 50-day filter (crypto_regime.json), small-cap breakouts < $100M with limit/auction exits
(radar_taken.json re-costed), Tel Aviv gap (tase_honest.json). Combined = average of the books' monthly %."""
import json
import numpy as np, pandas as pd
from radar_honest import tier
cr = json.load(open("crypto_regime.json")); ta = json.load(open("tase_honest.json"))
t = json.load(open("radar_taken.json"))
dly = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet", columns=["symbol", "date", "close", "volume"]).sort_values(["symbol", "date"])
dly["dv"] = dly.close * dly.volume
dly["adv"] = dly.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=10).mean())
adv = dly.set_index(["symbol", dly.date.dt.strftime("%Y-%m-%d")])["adv"].to_dict()
sm = {}
for x in t:
    a = adv.get((x["sym"], x["date"]))
    if x["set"] != "small" or a is None or not a < 100e6: continue
    old = x["R_gross"] - x["R_net"]
    old_pct = tier(x["m"]) + tier(x["exm"]) + 2e-4
    new_pct = tier(x["m"]) + 1e-4 + (1e-4 if x["why"] == "target" else 3e-4 if x["why"] == "time" else tier(x["exm"]) + 1e-4)
    r = x["R_gross"] - old * new_pct / old_pct
    sm[x["date"][:7]] = sm.get(x["date"][:7], 0.0) + r * 2.5
months = [m for m in sorted(set(cr["monthly_btc>sma50"]) | set(ta["monthly_test"])) if "2023-01" <= m <= "2026-11"]
C = np.array([cr["monthly_btc>sma50"].get(m, 0.0) for m in months])
S = np.array([sm.get(m, 0.0) for m in months])
T = np.array([ta["monthly_test"].get(m, 0.0) for m in months])
def st(v): return dict(mean=round(float(v.mean()), 2), median=round(float(np.median(v)), 2), worst=round(float(v.min()), 2),
                       worst_month=months[int(v.argmin())], pos=round(float((v > 0).mean() * 100), 1),
                       dd=round(float(min(0, (np.cumsum(v) - np.maximum.accumulate(np.cumsum(v))).min())), 2))
res = dict(months=len(months), crypto=st(C), small=st(S), tase=st(T),
           all3=st((C + S + T) / 3), crypto_small=st((C + S) / 2), crypto_tase=st((C + T) / 2),
           corr=dict(cs=round(float(np.corrcoef(C, S)[0, 1]), 2), ct=round(float(np.corrcoef(C, T)[0, 1]), 2),
                     st=round(float(np.corrcoef(S, T)[0, 1]), 2)),
           small_months_with_trades=int((S != 0).sum()))
for k, v in res.items(): print(k, v)
json.dump(res, open("out/combo.json", "w"), indent=1)
