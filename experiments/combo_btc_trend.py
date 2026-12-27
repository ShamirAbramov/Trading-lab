"""Round 2 (owner 27.12 "תמשיך לצמצם את הפערים"): does the BTC trend sleeve (crypto_btc_regime.py S3: hold BTC when its
prior close is above the 100-day average, else cash, 0.25% a side) improve the existing crypto + New York mix?
PRE-REGISTERED before running, nothing tuned on 2023+:
  base     the live mix: 62.9% crypto T1 resting-limit (monthly_paths.py, strict fills --pen 0.003 --same-bar-stop,
           variant chosen on 2017-2022) + 37.1% New York overnight ETF (chosen on 2017-2022). Weights set on 2017-2022.
  +BTC k   k = 10%, 20%, 30% of the account in the BTC trend sleeve, the rest split 62.9/37.1 as base.
  capped   each mix scaled so that its 2017-2022 worst month is at most -8% (the rest cash): scale set on train only.
Judged on 2023-01..2026-11: average month, worst month, max drawdown, months below 0. Local frozen data."""
import json
import os
import sys

sys.argv[1:] = ["--pen", "0.003", "--same-bar-stop", "1"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

cap = {}
MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
MP.t1("/tmp/dl/cr")
fx = MP.etf_daily("/tmp/dl/ny")
fx["date"] = pd.to_datetime(fx["date"])
MP.t2(fx)


def best(cands):
    tr = {v: float(MP.months(s[s.index.year <= 2022], "2017-01", "2022-12").mean()) for v, (s, b) in cands.items()}
    k = max(tr, key=tr.get)
    s = cands[k][0].copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return k, s.groupby(s.index.normalize()).sum()


kc, crypto = best(cap["T1_crypto_flush_catcher"])
kn, ny = best(cap["T2_overnight"])
h = pd.read_parquet("/tmp/dl/cr/crypto_1h.parquet", columns=["t", "open", "close", "symbol"])
h = h[h.symbol == "BTCUSDT"]
h["d"] = h.t.dt.floor("D")
b = h.groupby("d").agg(open=("open", "first"), close=("close", "last"))
reg = (b.close.shift(1) > b.close.rolling(100).mean().shift(1)).astype(float).shift(1).fillna(0)
ro = (b.open.shift(-1) / b.open - 1).fillna(0)
btc = reg * ro - (reg - reg.shift(1).fillna(0)).abs() * 0.0025
btc.index = btc.index.tz_localize(None)
S = pd.concat(dict(crypto=crypto, ny=ny, btc=btc), axis=1).fillna(0.0).sort_index()
S = S[S.index >= "2017-01-01"]


def monthly(day, a, z):
    m = (1 + day).groupby(day.index.to_period("M")).prod() - 1
    return m.reindex(pd.period_range(a, z, freq="M"), fill_value=0.0)


def st(m):
    eq = (1 + m).cumprod()
    return dict(avg=round(100 * float(m.mean()), 2), median=round(100 * float(m.median()), 2), worst=round(100 * float(m.min()), 2),
                max_dd=round(100 * float((eq / eq.cummax() - 1).min()), 1), losing=int((m < 0).sum()), months=len(m))


res = dict(chosen=dict(crypto=kc, ny=kn))
for k in (0.0, 0.1, 0.2, 0.3):
    day = S.crypto * (1 - k) * 0.629 + S.ny * (1 - k) * 0.371 + S.btc * k
    tr = monthly(day[day.index.year <= 2022], "2017-01", "2022-12")
    scale = min(1.0, 0.08 / abs(min(tr.min(), -1e-9)))
    for lab, sc in (("full", 1.0), ("capped", scale)):
        res[f"btc{int(k * 100)}_{lab}"] = dict(scale=round(scale, 2) if lab == "capped" else 1.0,
                                               train=st(monthly((day * sc)[day.index.year <= 2022], "2017-01", "2022-12")),
                                               test=st(monthly((day * sc)[day.index >= "2023-01-01"], "2023-01", "2026-11")))
mm = pd.DataFrame({c: monthly(S[c][S.index >= "2023-01-01"], "2023-01", "2026-11") for c in S})
res["corr_test"] = mm.corr().round(2).to_dict()
for k, v in res.items():
    print("MP_JSON", json.dumps({k: v}), flush=True)
json.dump(res, open("experiments/out/combo_btc_trend.json", "w"), indent=1)
