"""LOWVOL20 (the live 30% sleeve's rule) on Dot's 2006-2015 S&P 500 PIT extension: does it hold through 2008?
Owner 29.12 "אנחנו צריכים להוכיח היום רווחיות" + 28.12 "האימון צריך להתבצע על נתונים אמיתיים בלבד". Frozen rule, nothing
tuned: first session d of each month, members on d (Dot's strict_research_candidate) with a valid bar, the 20 with the
lowest 63-session volatility of daily adjusted returns (>= 50 returns), bought at the close of d+1, equal weight, held
to the close after the next signal day; 0.10% a side on turnover. Price floor: prior close > $5 (this package's close is
split-adjusted, raw close mostly absent: noted as a limit). A held name with no real price earns 0 that day (counted).
Benchmarks: SPY and equal-weight members, same timing. Aggregates only."""
import json
import os
import numpy as np, pandas as pd

D = os.environ.get("SP06_DIR", "/tmp/sp06/x")
p = pd.read_parquet(os.path.join(D, "daily_ohlc_source.parquet"), columns=["date", "symbol", "close", "adj_close", "valid_ohlcv"])
p["symbol"] = p.symbol.astype(str)
px = p.pivot_table(index="date", columns="symbol", values="adj_close", aggfunc="first").sort_index()
cl = p.pivot_table(index="date", columns="symbol", values="close", aggfunc="first").reindex_like(px)
ok = p.pivot_table(index="date", columns="symbol", values="valid_ohlcv", aggfunc="first").reindex_like(px).fillna(False).astype(bool)
cw = pd.read_parquet(os.path.join(D, "member_day_crosswalk.parquet"), columns=["source_symbol", "date", "strict_research_candidate"])
cw = cw[cw.strict_research_candidate.fillna(False).astype(bool)]
cw["source_symbol"] = cw.source_symbol.astype(str)
mem = pd.crosstab(pd.to_datetime(cw.date), cw.source_symbol).astype(bool).reindex(index=px.index, columns=px.columns, fill_value=False)
r = px.pct_change(fill_method=None)
vol = r.rolling(63, min_periods=50).std()
elig = mem & ok & (cl.shift(1) > 5)
idx = px.index
dates = idx[idx >= "2006-04-01"]
sig = list(pd.Series(dates, index=dates).groupby(dates.to_period("M")).first().values)
pos = {d: i for i, d in enumerate(idx)}
spy_ok = "SPY" in px.columns
print("ROWS", len(p), "MEMBER_DAYS", int(mem.values.sum()), "SPY", spy_ok, flush=True)


def book(picker, cost=0.001):
    held = pd.DataFrame(0.0, index=idx, columns=px.columns)
    npick = []
    for k, d in enumerate(sig):
        i = pos[d]
        if i + 1 >= len(idx):
            break
        e0 = idx[i + 1]
        end = idx[pos[sig[k + 1]] + 1] if k + 1 < len(sig) and pos[sig[k + 1]] + 1 < len(idx) else idx[-1]
        pk = picker(d)
        npick.append(len(pk))
        if pk:
            sl = (held.index > e0) & (held.index <= end)
            held.loc[sl, pk] = 1.0 / len(pk)
    held = held.loc[dates]
    rr = r.loc[dates]
    miss = int(((held > 0) & rr.isna()).sum().sum())
    gross = (held * rr.fillna(0.0)).sum(axis=1)
    turn = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    return gross - cost * turn, miss, (min(npick), max(npick)) if npick else None


def stats(s, lo="2006-05-01", hi="2016-01-01"):
    s = s[(s.index >= lo) & (s.index < hi)]
    mo = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    eq = (1 + s).cumprod()
    return dict(month_avg=round(100 * mo.mean(), 2), worst_month=round(100 * mo.min(), 1),
                worst_at=str(mo.idxmin()), dd=round(100 * (eq / eq.cummax() - 1).min(), 1),
                losing=int((mo < 0).sum()), months=len(mo))


lv = lambda d: list(vol.loc[d].where(elig.loc[d]).dropna().nsmallest(20).index)
ew = lambda d: list(elig.loc[d][elig.loc[d]].index)
res = {}
for name, f, c in (("LOWVOL20", lv, 0.001), ("EW", ew, 0.001)) + ((("SPY", lambda d: ["SPY"], 0.0),) if spy_ok else ()):
    s, miss, npk = book(f, c)
    res[name] = dict(all=stats(s), crisis_2007_09=stats(s, "2007-07-01", "2009-07-01"), y2008=stats(s, "2008-01-01", "2009-01-01"),
                     missing_price_days=miss, picks_min_max=npk,
                     by_year={y: stats(s, f"{y}-01-01", f"{y + 1}-01-01")["month_avg"] for y in range(2006, 2016)})
print("LV06", json.dumps(res), flush=True)
