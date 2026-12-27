"""Slower S&P 500 methods on Dot's point-in-time data (owner 27.12 "תמשיך הלאה בפיתוח ובמשימות שלך"). The daily
methods lost to costs (ny_sp500_pit.py), so these hold for weeks. Pre-registered, fixed before any result, no tuning:
  EW       every member, equal weight, rebalanced monthly (benchmark)
  SPY      buy and hold (benchmark)
  MOM      20 members with the best return from 252 to 21 sessions back, monthly
  MOM_R    MOM, but cash on any day after a close with SPY below its 200-day average
  REV      weekly: of the 250 most traded members, the 20 with the worst 5-session return, held 5 sessions
  LOWVOL   20 members with the lowest 63-session volatility, monthly
Signals use closes up to d; the weights earn from the close of d+1 (one session of delay). Cost 0.10% a side on
turnover (stress 0.25%). Eligible: an S&P 500 member on d (Dot's crosswalk), prior raw close > $5, valid bar. A name
whose prices stop is held as cash. Train 2016-2021, test 2022-2026-12. Monthly = compounded daily returns."""
import json
import os
import numpy as np, pandas as pd

D = os.environ.get("SP500_DIR", "/tmp/sp/x")
p = pd.read_parquet(os.path.join(D, "daily_ohlc.parquet"),
                    columns=["symbol", "date", "adj_close", "raw_close", "raw_volume", "valid_ohlcv", "executable_candidate"])
p["symbol"] = p.symbol.astype(str)
p = p[p.date >= "2015-01-01"]
px = p.pivot(index="date", columns="symbol", values="adj_close").sort_index()
raw = p.pivot(index="date", columns="symbol", values="raw_close").reindex_like(px)
dv = (p.raw_close * p.raw_volume).where(p.valid_ohlcv)
dvp = p.assign(dv=dv).pivot(index="date", columns="symbol", values="dv").reindex_like(px)
okp = p.assign(ok=p.valid_ohlcv & p.executable_candidate).pivot(index="date", columns="symbol", values="ok").reindex_like(px)
cw = pd.read_parquet(os.path.join(D, "member_day_crosswalk.parquet"), columns=["source_symbol", "date", "strict_research_candidate"])
cw = cw[cw.strict_research_candidate]
cw["source_symbol"] = cw.source_symbol.astype(str)
cw["date"] = cw.date.astype("datetime64[us]")
mem = pd.crosstab(cw.date, cw.source_symbol).astype(bool).reindex(index=px.index, columns=px.columns, fill_value=False)
ret = px.pct_change(fill_method=None).fillna(0.0)
spy = px["SPY"]
elig = mem & okp.fillna(False).astype(bool) & (raw.shift(1) > 5)
dates = px.index[px.index >= "2016-01-01"]
month_first = pd.Series(dates, index=dates).groupby(dates.to_period("M")).first().values
week_first = pd.Series(dates, index=dates).groupby(dates.to_period("W")).first().values


def topk(score, mask, k=20, low=False):
    s = score.where(mask).dropna()
    if not len(s):
        return []
    return list((s.nsmallest(k) if low else s.nlargest(k)).index)


mom = px.shift(21) / px.shift(252) - 1
vol = ret.rolling(63, min_periods=50).std()
r5 = px / px.shift(5) - 1
adv = dvp.shift(1).rolling(20, min_periods=15).mean()
bull = spy > spy.rolling(200).mean()


def run(name, cost):
    w = pd.DataFrame(0.0, index=dates, columns=px.columns)
    cur = pd.Series(0.0, index=px.columns)
    rebal = set(week_first) if name == "REV" else set(month_first)
    for d in dates:
        if name == "SPY":
            cur = pd.Series(0.0, index=px.columns); cur["SPY"] = 1.0
        elif d in rebal:
            m = elig.loc[d]
            if name == "EW":
                pick = list(m[m].index)
            elif name in ("MOM", "MOM_R"):
                pick = topk(mom.loc[d], m)
            elif name == "LOWVOL":
                pick = topk(vol.loc[d], m, low=True)
            else:
                liq = adv.loc[d].where(m).dropna().nlargest(250).index
                pick = topk(r5.loc[d], m & m.index.isin(liq), low=True)
            cur = pd.Series(0.0, index=px.columns)
            if pick:
                cur[pick] = 1.0 / len(pick)
        tw = cur * (0.0 if name == "MOM_R" and not bool(bull.loc[d]) else 1.0)
        w.loc[d] = tw
    held = w.shift(1).fillna(0.0)                      # weights set at the close of d earn from d+1
    gross = (held * ret.loc[dates]).sum(axis=1)
    turn = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    return gross - cost * turn


def stats(r, lo, hi):
    r = r[(r.index >= lo) & (r.index < hi)]
    mon = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    eq = (1 + r).cumprod()
    return dict(month_mean=round(100 * float(mon.mean()), 2), worst=round(100 * float(mon.min()), 2),
                dd=round(100 * float((eq / eq.cummax() - 1).min()), 1), pos_months=round(100 * float((mon > 0).mean())),
                n_months=int(len(mon)))


if os.environ.get("SAVE_DAILY"):                          # daily series for combo_lowvol.py (local only)
    pd.DataFrame({k: run(k, 0.001) for k in ("SPY", "LOWVOL")}).to_parquet(os.environ["SAVE_DAILY"])
    raise SystemExit
out = {}
for name in ("SPY", "EW", "MOM", "MOM_R", "REV", "LOWVOL"):
    out[name] = {}
    for cost in (0.001, 0.0025):
        r = run(name, cost)
        out[name][f"cost{cost}"] = dict(train=stats(r, "2016", "2022"), test=stats(r, "2022", "2027"))
    print("SLOW", name, json.dumps(out[name]), flush=True)
os.makedirs("experiments/out", exist_ok=True)
json.dump(out, open("experiments/out/sp500_slow.json", "w"), indent=1)
