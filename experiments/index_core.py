"""Index core beside the combined paper book (owner 01.01.2027: "יש היום מדדים שנותנים תשואה שנתית של עשר, חמש עשרה,
עשרים אחוז. תבדוק מה עומד מאחורי ההצלחות שלהם, ובוא נתחיל ליישם אותם אצלנו"). Real data only: the same frozen sleeve
series as combo_walkforward.py (crypto limit, NY overnight, BTC trend, S&P 500 low-volatility) and Dot's daily ETF closes
(adj_close, dividends reinvested) for SPY and QQQ.
PRE-REGISTERED 01.01.2027 09:55Z, before running. Monthly rebalance to fixed weights (what the book does at each
deposit), so a month's return is the weighted sum of the sleeves' months. Index sleeves pay 0.02% a month (fund fee
and rebalance). Walk-forward out-of-sample 2019-01..2026-11 (sleeve picks and W2 weights use only earlier data),
also 2023-01..2026-11. Variants:
  book      the live book: W2 inverse-volatility over the 4 sleeves
  core50    50% SPY + 50% book            core50q  50% (SPY/QQQ half each) + 50% book
  core70    70% SPY + 30% book            inv5     inverse volatility over the 4 sleeves + SPY (before Y)
  spy, qqq  the index alone              spy_lv    50% SPY + 50% low-volatility (no crypto, no overnight)
Money: ₪20,000 at the start, ₪2,000 at the start of each later month, profits stay in (like the reports).
Judge by average month, worst month, drawdown (owner 27.12 "כמה שפחות הפסדים"). Currency effects are left out."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_walkforward as WF  # noqa: E402  (re-runs the walk-forward; exposes the sleeves)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CB = WF.CB
d = pd.read_parquet(os.environ.get("PIT_DAILY", "/tmp/sp/x/daily_ohlc.parquet"), columns=["symbol", "date", "adj_close"])
etf = {}
for s in ("SPY", "QQQ"):
    x = d[d.symbol == s].set_index("date")["adj_close"].sort_index()
    x.index = pd.to_datetime(x.index)
    etf[s] = x.pct_change().dropna()
FEE = 0.0002



idx = WF.idx
M = {}
years = range(2019, 2027)
rows = {k: [] for k in ("book", "core50", "core50q", "core70", "inv5", "spy", "qqq", "spy_lv")}
picks = {}
spy_m = CB.monthly(etf["SPY"], "2016-02", "2026-11") - FEE
qqq_m = CB.monthly(etf["QQQ"], "2016-02", "2026-11") - FEE
for y in years:
    end = pd.Timestamp(f"{y}-01-01")
    kc = max(WF.crypto, key=lambda k: WF.mavg(WF.crypto[k], end))
    kn = max(WF.ny, key=lambda k: WF.mavg(WF.ny[k], end))
    parts = dict(crypto=WF.crypto[kc].reindex(idx).fillna(0.0), ny=WF.ny[kn].reindex(idx).fillna(0.0),
                 btc=WF.btc.reindex(idx).fillna(0.0), lv=WF.lv.reindex(idx).fillna(0.0))
    pm = {k: CB.monthly(v, "2017-01", "2026-11") for k, v in parts.items()}
    pm["spy"], pm["qqq"] = spy_m.reindex(pm["lv"].index, fill_value=0.0), qqq_m.reindex(pm["lv"].index, fill_value=0.0)
    before = pm["lv"].index < pd.Period(end, "M")
    inv4 = {k: 1 / max(float(pm[k][before].std()), 1e-4) for k in ("crypto", "ny", "btc", "lv")}
    w4 = {k: v / sum(inv4.values()) for k, v in inv4.items()}
    inv5 = dict(inv4, spy=1 / max(float(pm["spy"][before].std()), 1e-4))
    w5 = {k: v / sum(inv5.values()) for k, v in inv5.items()}
    sel = (pm["lv"].index >= pd.Period(end, "M")) & (pm["lv"].index <= pd.Period(f"{y}-12", "M"))
    book = sum(pm[k] * w for k, w in w4.items())
    var = dict(book=book, core50=0.5 * pm["spy"] + 0.5 * book, core50q=0.25 * pm["spy"] + 0.25 * pm["qqq"] + 0.5 * book,
               core70=0.7 * pm["spy"] + 0.3 * book, inv5=sum(pm[k] * w for k, w in w5.items()), spy=pm["spy"],
               qqq=pm["qqq"], spy_lv=0.5 * pm["spy"] + 0.5 * pm["lv"])
    for k, v in var.items():
        rows[k].append(v[sel])
    picks[y] = dict(W2={k: round(v, 3) for k, v in w4.items()}, inv5={k: round(v, 3) for k, v in w5.items()})


def money(m, start=20000.0, dep=2000.0):
    v, paid = 0.0, 0.0
    for i, r in enumerate(m.values):
        add = start if i == 0 else dep
        v, paid = (v + add) * (1 + r), paid + add
    return round(v), round(paid)


res = dict(picks=picks)
for k, parts in rows.items():
    m = pd.concat(parts).sort_index()
    m = m[~m.index.duplicated()]
    s = CB.st(m)
    s["years_pct"] = round(100 * (float((1 + m).prod()) ** (12 / len(m)) - 1), 1)
    s["value_ils"], s["paid_ils"] = money(m)
    m23 = m[m.index >= pd.Period("2023-01", "M")]
    s23 = CB.st(m23)
    s23["value_ils"], s23["paid_ils"] = money(m23)
    s23["years_pct"] = round(100 * (float((1 + m23).prod()) ** (12 / len(m23)) - 1), 1)
    res[k] = dict(y2019_26=s, y2023_26=s23, worst3=[(str(p), round(100 * float(v), 1)) for p, v in m.nsmallest(3).items()])
for k, v in res.items():
    print("IC_JSON", json.dumps({k: v}), flush=True)
os.makedirs("experiments/out", exist_ok=True)
json.dump(res, open("experiments/out/index_core.json", "w"), indent=1)
