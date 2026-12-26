"""Dynamic universe vs fixed basket vs cash vs matched random exposure (collab #1, 26.12 19:15Z item 3; owner 26.12
"כן, להתחיל"). Same four daily methods as ny_dynamic_daily.py (ON, OC, GAPDN, GAPUP_S), same costs, same frozen release.
Universes, each decided with prior data only:
  dynamic   every day the top 250 by 20-day average dollar volume (prior days)
  fixed     the top 250 as ranked on the FIRST trading day of each period, then held for the whole period
            (train 2016-2021, test 2022-2026; names that vanish simply stop trading)
  random    every day 250 names drawn at random from all names with >= $5M 20-day ADV and price > $2 (10 draws)
  cash      0
Monthly result = sum of daily means (the account split over that day's positions); months with no trade = 0.
Nothing is tuned: methods, costs and the 250 come from ny_dynamic_daily.py, chosen before this test.
LIMIT: the release lacks most S&P 500 names, so 'top 250' is the top of what we have."""
import json
import numpy as np, pandas as pd
a = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet")
ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet")
ny = ny[(ny.m >= 0) & (ny.m < 390)].sort_values(["symbol", "date", "m"])
b = ny.groupby(["symbol", "date"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                       close=("close", "last"), volume=("volume", "sum")).reset_index()
del ny
d = pd.concat([a, b]).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
del a, b
d["dv"] = d.close * d.volume
d["adv"] = d.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=15).mean())
d["pc"] = d.groupby("symbol")["close"].shift(1)
d["no"] = d.groupby("symbol")["open"].shift(-1)
d = d[d.pc.notna() & (d.close > 2) & d.adv.notna()]
d["gap"] = d.open / d.pc - 1
d = d[(d.gap.abs() < 0.5) & ((d.close / d.open - 1).abs() < 0.5)].copy()
d["rk"] = d.groupby("date")["adv"].rank(ascending=False, method="first")
C_OPEN, C_CLOSE, COM = 0.0015, 0.0003, 0.0002
oc = (d.close / d.open - 1 - C_OPEN - C_CLOSE - 2 * COM) * 100
M = {"ON": (d.no / d.close - 1 - C_CLOSE - C_OPEN - 2 * COM) * 100, "OC": oc,
     "GAPDN": oc.where(d.gap <= -0.01),
     "GAPUP_S": ((1 - d.close / d.open) - C_OPEN - C_CLOSE - 2 * COM).where(d.gap >= 0.01) * 100}
PER = (("train", "2016", "2022"), ("test", "2022", "2027"))
months = {lab: pd.period_range(f"{lo}-01", f"{int(hi) - 1}-12", freq="M").strftime("%Y-%m") for lab, lo, hi in PER}
last = d.date.max().strftime("%Y-%m")
months["test"] = [m for m in months["test"] if m <= last]


def stats(mask, r, lab):
    lo, hi = [p[1:] for p in PER if p[0] == lab][0]
    x = pd.DataFrame(dict(date=d.date[mask], r=r[mask])).dropna()
    x = x[(x.date >= lo) & (x.date < hi)]
    day = x.groupby("date")["r"].mean()
    mon = day.groupby(day.index.strftime("%Y-%m")).sum().reindex(months[lab], fill_value=0.0)
    return dict(n=int(len(x)), per_trade=round(float(x.r.mean()), 3) if len(x) else None,
                month_mean=round(float(mon.mean()), 2), worst=round(float(mon.min()), 2),
                pos_months=round(float((mon > 0).mean() * 100), 0))


dyn = d.rk <= 250
fixed = pd.Series(False, index=d.index)
for lab, lo, hi in PER:
    first = d.date[d.date >= lo].min()
    names = set(d.symbol[(d.date == first) & (d.rk <= 250)])
    fixed |= d.symbol.isin(names) & (d.date >= lo) & (d.date < hi)
pool = d.adv >= 5e6
rng = np.random.default_rng(7)
res = {}
for k, r in M.items():
    res[k] = {}
    for lab, _, _ in PER:
        rnd = []
        for s in range(10):
            key = pd.Series(rng.random(len(d)), index=d.index).where(pool)
            pick = key.groupby(d.date).rank(method="first") <= 250
            rnd.append(stats(pick & pool, r, lab)["month_mean"])
        res[k][lab] = dict(dynamic=stats(dyn, r, lab), fixed=stats(fixed, r, lab),
                           random_month_mean=dict(mean=round(float(np.mean(rnd)), 2), lo=round(float(min(rnd)), 2),
                                                  hi=round(float(max(rnd)), 2)), cash=0.0)
    print("MP_JSON", json.dumps({k: res[k]}), flush=True)
json.dump(res, open("experiments/out/ny_universe_compare.json", "w"), indent=1)
