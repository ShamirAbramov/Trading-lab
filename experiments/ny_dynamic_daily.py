"""SUPERSEDES experiments/ny_large.py (fixed 39-symbol list, invalid by the owner's 23.12 rule). New York large names WITHOUT a fixed list (owner 23.12: "אני לא קבעתי שום דבר כזה"). Every day the universe is
re-picked: the top 250 by 20-day average dollar volume (prior days only) among ALL symbols with daily data in the
frozen release (daily_ohlc: 7,450 listed candidates incl. delisted, plus the minute set's daily bars). Daily bars
only, so only methods that need open/close: ON (close -> next open), GAPDN (gap <= -1%: buy the open, sell the
close), GAPUP_S (gap >= +1%: short the open, cover the close), OC (buy every open, sell the close). Costs: 0.15%
at the open, 0.03% at the closing auction, + $0.005/share (~0.02%). Train 2016-2021, test 2022-2026.
LIMIT: the release lacks most S&P 500 names (only the 39 of the minute set are in it), so 'top 250' here is the top
of what we have, not of the whole market."""
import json
from collections import defaultdict
import numpy as np, pandas as pd
a = pd.read_parquet("/tmp/dl/sc/daily_ohlc.parquet")
ny = pd.read_parquet("/tmp/dl/ny/min1_fixed_2016_2026.parquet")
ny = ny[(ny.m >= 0) & (ny.m < 390)].sort_values(["symbol", "date", "m"])
b = ny.groupby(["symbol", "date"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                       close=("close", "last"), volume=("volume", "sum")).reset_index()
d = pd.concat([a, b]).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
d["dv"] = d.close * d.volume
d["adv"] = d.groupby("symbol")["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=15).mean())
d["pc"] = d.groupby("symbol")["close"].shift(1); d["no"] = d.groupby("symbol")["open"].shift(-1)
d = d[d.pc.notna() & (d.close > 2)]
d["rk"] = d.groupby("date")["adv"].rank(ascending=False, method="first")
u = d[d.rk <= 250].copy()
u["gap"] = u.open / u.pc - 1
ok = (u.gap.abs() < 0.5) & ((u.close / u.open - 1).abs() < 0.5)
u = u[ok]
C_OPEN, C_CLOSE, COM = 0.0015, 0.0003, 0.0002
R = {}
R["ON"] = (u.no / u.close - 1 - C_CLOSE - C_OPEN - 2 * COM) * 100
oc = (u.close / u.open - 1 - C_OPEN - C_CLOSE - 2 * COM) * 100
R["OC"] = oc
R["GAPDN"] = oc.where(u.gap <= -0.01)
R["GAPUP_S"] = ((1 - u.close / u.open) - C_OPEN - C_CLOSE - 2 * COM).where(u.gap >= 0.01) * 100
res = dict(universe=dict(symbols_total=int(d.symbol.nunique()), per_day=250,
                         in_fixed39_share=round(float(u.symbol.isin(set(b.symbol)).mean() * 100), 1)))
for k, r in R.items():
    x = pd.DataFrame(dict(date=u.date, r=r)).dropna()
    x["mo"] = x.date.dt.strftime("%Y-%m")
    day = x.groupby("date")["r"].mean()                       # the account split over that day's positions
    mon = day.groupby(day.index.strftime("%Y-%m")).sum()
    out = {}
    for lab, lo, hi in (("train", "2016", "2022"), ("test", "2022", "2027")):
        mv = mon[(mon.index >= lo) & (mon.index < hi)]; xx = x[(x.mo >= lo) & (x.mo < hi)]; h = len(mv) // 2
        out[lab] = dict(n=int(len(xx)), per_trade=round(float(xx.r.mean()), 3), month_mean=round(float(mv.mean()), 2),
                        worst=round(float(mv.min()), 2), h1=round(float(mv.iloc[:h].mean()), 2), h2=round(float(mv.iloc[h:].mean()), 2))
    res[k] = out; print(k, out)
print(res["universe"])
json.dump(res, open("out/ny_dynamic_daily.json", "w"), indent=1)
