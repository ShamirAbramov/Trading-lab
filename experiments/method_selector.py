"""Method selector (owner 30.12 "תמשיך לעבוד על מנגנון הבחירה"; his 21.12 principle "מתאימים את עצמנו כל פעם בהתאם
לשוק וכל פעם משתמשים בשיטה המתאימה"). PRE-REGISTERED 30.12 15:40 IL, before running.
Sleeves (daily returns, as in combo_walkforward.py): crypto resting-limit variant chosen per year from data before
that year, SOXL overnight, BTC trend, S&P 500 low-volatility; plus cash (0).
At the start of each month m, using only data before m, a selector sets the weights:
  W2     the live split: inverse volatility of monthly returns before the year (as live from 30.12)
  EQ     25% each
  MOM6   inverse-volatility weights over the sleeves whose last 6 months compounded > 0; the rest goes to cash
  MOM3   as MOM6 with 3 months
  REG    SPY regime at the month start (trend: last close vs its 200-day average; volatility: 20-day realised vol in
         the bottom / middle / top third of all earlier values, >= 252 of them); inverse-volatility weights over the
         sleeves whose average month in that same regime before m (>= 6 such months) was > 0; with too few months, W2
  RAND   200 draws of random weights each month (Dirichlet 1,1,1,1), the chance baseline
Switching cost: 0.1% of the share of the book moved at each month start (sum |w_new - w_old| / 2).
Scored 2019-01..2026-11 (monthly): average, median, worst month, max drawdown, losing months; also 2023-26 and
2025-26. Pass (for a paper trial only): beats W2 on average AND on worst month or drawdown in 2023-26 and in 2025-26,
and beats 90% of the random draws on average 2023-26."""
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

sys.argv = ["x"]
g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "combo_walkforward.py"), run_name="lib")
CB, crypto, ny, btc, lv, idx, mavg, mstd = (g[k] for k in ("CB", "crypto", "ny", "btc", "lv", "idx", "mavg", "mstd"))
px = pd.read_parquet(os.path.join(os.environ.get("SP_DIR", "/tmp/sp/x"), "daily_ohlc.parquet"), columns=["symbol", "date", "close"])
spy = px[px.symbol == "SPY"].set_index("date")["close"].sort_index()
spy.index = pd.to_datetime(spy.index)

KEYS = ["crypto", "ny", "btc", "lv"]
daily = {}
for y in range(2017, 2027):
    end = pd.Timestamp(f"{y}-01-01")
    kc = max(crypto, key=lambda k: mavg(crypto[k], end)) if y >= 2018 else "x0.03_tp0.04_sl0.08_h6"
    kn = max(ny, key=lambda k: mavg(ny[k], end)) if y >= 2018 else "SOXL"
    sel = (idx >= end) & (idx < pd.Timestamp(f"{y + 1}-01-01"))
    for k, s in (("crypto", crypto[kc]), ("ny", ny[kn]), ("btc", btc), ("lv", lv)):
        daily.setdefault(k, []).append(s.reindex(idx).fillna(0.0)[sel])
daily = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in daily.items()})
mon = (1 + daily).groupby(daily.index.to_period("M")).prod() - 1
months = [m for m in mon.index if pd.Period("2019-01", "M") <= m <= pd.Period("2026-11", "M")]


def regime_at(m):
    s = spy[spy.index < m.start_time]
    if len(s) < 252 + 200:
        return None
    trend = "up" if s.iloc[-1] > s.iloc[-200:].mean() else "down"
    r = s.pct_change()
    vol = r.rolling(20).std().dropna()
    cur, hist = vol.iloc[-1], vol.iloc[:-1]
    if len(hist) < 252:
        return None
    q = (hist < cur).mean()
    return trend + "_" + ("calm" if q < 1 / 3 else "normal" if q < 2 / 3 else "stormy")


REG = {m: regime_at(m) for m in mon.index}


def invvol(hist, keys):
    if not keys:
        return {}
    v = {k: 1 / max(float(hist[k].std()), 1e-4) for k in keys}
    t = sum(v.values())
    return {k: x / t for k, x in v.items()}


def w2(m):
    end = pd.Timestamp(f"{m.year}-01-01")
    h = mon[(mon.index < pd.Period(end, "M")) & (mon.index >= pd.Period("2017-01", "M"))]
    return invvol(h, KEYS)


def weights(name, m):
    h = mon[(mon.index < m) & (mon.index >= pd.Period("2017-01", "M"))]
    if name == "W2":
        return w2(m)
    if name == "EQ":
        return {k: 0.25 for k in KEYS}
    if name in ("MOM6", "MOM3"):
        n = 6 if name == "MOM6" else 3
        last = (1 + h.iloc[-n:]).prod() - 1
        return invvol(h, [k for k in KEYS if last[k] > 0])
    if name == "REG":
        r = REG.get(m)
        same = h[[REG.get(x) == r for x in h.index]] if r else h.iloc[:0]
        if r is None or len(same) < 6:
            return w2(m)
        return invvol(h, [k for k in KEYS if same[k].mean() > 0])
    raise ValueError(name)


def run(wfun):
    out, prev = [], {k: 0.0 for k in KEYS}
    for m in months:
        w = wfun(m)
        turn = sum(abs(w.get(k, 0.0) - prev.get(k, 0.0)) for k in KEYS) / 2
        out.append(sum(w.get(k, 0.0) * mon.loc[m, k] for k in KEYS) - 0.001 * turn)
        prev = w
    return pd.Series(out, index=pd.PeriodIndex(months, freq="M"))


def stats(s):
    return {"all": CB.st(s), "y2023_26": CB.st(s[s.index >= pd.Period("2023-01", "M")]),
            "y2025_26": CB.st(s[s.index >= pd.Period("2025-01", "M")])}


res = {n: stats(run(lambda m, n=n: weights(n, m))) for n in ("W2", "EQ", "MOM6", "MOM3", "REG")}
rng = np.random.default_rng(0)
ravg = []
for _ in range(200):
    ws = {m: dict(zip(KEYS, rng.dirichlet(np.ones(4)))) for m in months}
    ravg.append(stats(run(lambda m: ws[m]))["y2023_26"]["avg"])
res["RAND_2023_26_avg_pctiles"] = {p: round(float(np.percentile(ravg, p)), 2) for p in (10, 50, 90)}
for n in ("EQ", "MOM6", "MOM3", "REG"):
    res[n]["share_random_ge_2023_26_avg"] = round(float(np.mean(np.array(ravg) >= res[n]["y2023_26"]["avg"])), 3)
from collections import Counter
res["regime_counts_2019_26"] = dict(Counter(REG.get(m) for m in months))
for k, v in res.items():
    print("SEL", k, json.dumps(v), flush=True)
