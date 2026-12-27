"""S&P 500 point-in-time rerun of ny_universe_compare.py (owner 26.12 "כן, לבקש מ-Dot", 27.12 "בוא נמשיך עם הפיתוח
והשלמת הנתונים ההכרחים"). Data: Dot's private package (2016-01-04..2026-12-24, 773 historical tickers, delisted names in),
read from SP500_DIR; it is not in this repo.
Pre-registered, nothing tuned: the same four daily methods (ON, OC, GAPDN, GAPUP_S), the same costs, the same periods and
the same 250 as ny_universe_compare.py / ny_dynamic_daily.py. Universes, each from data known before the day:
  sp500     every name that is an S&P 500 member on that day (Dot's crosswalk, strict_research_candidate)
  top250    the 250 members with the highest 20-day average dollar volume (raw close x raw volume, prior days)
  random    250 members drawn at random each day (10 draws)
  cash      0
Prices: split/dividend-adjusted OHLC for returns (ratios), raw close for the $2 floor (prior day), as Dot's README says.
A trade needs a valid, executable bar on its day (and on the next day for ON). Monthly = sum of daily means; no trade = 0."""
import json
import os
import numpy as np, pandas as pd

D = os.environ.get("SP500_DIR", "/tmp/sp/x")
p = pd.read_parquet(os.path.join(D, "daily_ohlc.parquet"),
                    columns=["symbol", "date", "open", "high", "low", "close", "raw_close", "raw_volume",
                             "valid_ohlcv", "executable_candidate", "no_trade_flag"])
p["symbol"] = p.symbol.astype(str)
cw = pd.read_parquet(os.path.join(D, "member_day_crosswalk.parquet"),
                     columns=["source_symbol", "date", "strict_research_candidate"])
cw = cw[cw.strict_research_candidate].rename(columns={"source_symbol": "symbol"})[["symbol", "date"]]
cw["symbol"] = cw.symbol.astype(str)
cw["date"] = cw.date.astype("datetime64[us]")
cw["member"] = True
d = p.sort_values(["symbol", "date"]).reset_index(drop=True)
del p
d["ok"] = d.valid_ohlcv & d.executable_candidate & ~d.no_trade_flag
d["dv"] = (d.raw_close * d.raw_volume).where(d.ok)
g = d.groupby("symbol")
d["adv"] = g["dv"].transform(lambda v: v.shift(1).rolling(20, min_periods=15).mean())
d["prc"] = g["raw_close"].shift(1)
d["pc"] = g["close"].shift(1)
d["no"] = g["open"].shift(-1)
d["nok"] = g["ok"].shift(-1).fillna(False).astype(bool)
d = d.merge(cw.drop_duplicates(["symbol", "date"]), on=["symbol", "date"], how="left")
d["member"] = d.member.fillna(False).astype(bool)
d = d[d.member & d.ok & d.pc.notna() & (d.prc > 2) & (d.date >= "2016-01-01")].copy()
d["gap"] = d.open / d.pc - 1
d = d[(d.gap.abs() < 0.5) & ((d.close / d.open - 1).abs() < 0.5)].copy()
d["rk"] = d.groupby("date")["adv"].rank(ascending=False, method="first")
C_OPEN, C_CLOSE, COM = 0.0015, 0.0003, 0.0002
oc = (d.close / d.open - 1 - C_OPEN - C_CLOSE - 2 * COM) * 100
M = {"ON": ((d.no / d.close - 1 - C_CLOSE - C_OPEN - 2 * COM) * 100).where(d.nok), "OC": oc,
     "GAPDN": oc.where(d.gap <= -0.01),
     "GAPUP_S": ((1 - d.close / d.open) - C_OPEN - C_CLOSE - 2 * COM).where(d.gap >= 0.01) * 100}
PER = (("train", "2016", "2022"), ("test", "2022", "2027"))
last = d.date.max().strftime("%Y-%m")
months = {lab: [m for m in pd.period_range(f"{lo}-01", f"{int(hi) - 1}-12", freq="M").strftime("%Y-%m") if m <= last]
          for lab, lo, hi in PER}


def stats(mask, r, lab):
    lo, hi = [q[1:] for q in PER if q[0] == lab][0]
    x = pd.DataFrame(dict(date=d.date[mask], r=r[mask])).dropna()
    x = x[(x.date >= lo) & (x.date < hi)]
    day = x.groupby("date")["r"].mean()
    mon = day.groupby(day.index.strftime("%Y-%m")).sum().reindex(months[lab], fill_value=0.0)
    return dict(n=int(len(x)), per_trade=round(float(x.r.mean()), 3) if len(x) else None,
                month_mean=round(float(mon.mean()), 2), worst=round(float(mon.min()), 2),
                pos_months=round(float((mon > 0).mean() * 100), 0))


allm = pd.Series(True, index=d.index)
top = d.rk <= 250
rng = np.random.default_rng(7)
res = dict(data=dict(rows=int(len(d)), names=int(d.symbol.nunique()), first=str(d.date.min().date()),
                     last=str(d.date.max().date()), members_per_day=round(float(d.groupby("date").size().mean()), 1)))
for k, r in M.items():
    res[k] = {}
    for lab, _, _ in PER:
        rnd = []
        for s in range(10):
            key = pd.Series(rng.random(len(d)), index=d.index)
            rnd.append(stats(key.groupby(d.date).rank(method="first") <= 250, r, lab)["month_mean"])
        res[k][lab] = dict(sp500=stats(allm, r, lab), top250=stats(top, r, lab),
                           random_month_mean=dict(mean=round(float(np.mean(rnd)), 2), lo=round(float(min(rnd)), 2),
                                                  hi=round(float(max(rnd)), 2)), cash=0.0)
    print("SP_JSON", json.dumps({k: res[k]}), flush=True)
os.makedirs("experiments/out", exist_ok=True)
json.dump(res, open("experiments/out/ny_sp500_pit.json", "w"), indent=1)
print("DATA", json.dumps(res["data"]))
