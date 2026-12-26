"""BTC regime variants (round 2 of crypto_trend_xs.py, 26.12). PRE-REGISTERED before running, no tuning:
  S3      hold BTC when its prior close > 100-day average, else cash (round 1)
  S3v     S3 with exposure = min(1, 50% / annualised 20-day realised vol) (volatility target, textbook default)
  S3h     S3 only inside 0-540 days after a halving (2016-07-09, 2020-05-11, 2024-04-20; dates known in advance;
          owner 22.12 "בקריפטו תתייחס לחציון של הביטקוין כל 4 שנים")
  S3hv    both
Same data, open-to-open fills, cost 0.25% a side, train 2018-2022 / test 2023-01..2026-11."""
import json
import numpy as np, pandas as pd
h = pd.read_parquet("/tmp/dl/cr/crypto_1h.parquet", columns=["t", "open", "close", "symbol"])
h = h[h.symbol == "BTCUSDT"]
h["d"] = h.t.dt.floor("D")
b = h.groupby("d").agg(open=("open", "first"), close=("close", "last"))
reg = (b.close.shift(1) > b.close.rolling(100).mean().shift(1)).astype(float)
vol = b.close.pct_change().rolling(20).std().shift(1) * np.sqrt(365)
vt = (0.5 / vol).clip(upper=1.0).fillna(0)
halv = [pd.Timestamp(x, tz="UTC") for x in ("2016-07-09", "2020-05-11", "2024-04-20")]
since = pd.Series([min([(t - x).days for x in halv if t >= x] or [9999]) for t in b.index], index=b.index)
cyc = ((since >= 0) & (since <= 540)).astype(float)
ro = (b.open.shift(-1) / b.open - 1).fillna(0)
COST = 0.0025


def run(w):
    w = w.shift(1).fillna(0)                      # decided at close t, held from open t+1
    return w * ro - (w - w.shift(1).fillna(0)).abs() * COST


def rep(r):
    out = {}
    for lab, lo, hi in (("train", "2018-01-01", "2023-01-01"), ("test", "2023-01-01", "2026-12-01")):
        x = r[(r.index >= lo) & (r.index < hi)]
        eq = (1 + x).cumprod(); mon = (1 + x).groupby(x.index.strftime("%Y-%m")).prod() - 1
        out[lab] = dict(month_mean=round(100 * mon.mean(), 2), worst=round(100 * mon.min(), 2), pos=round(100 * (mon > 0).mean()),
                        max_dd=round(100 * (eq / eq.cummax() - 1).min(), 1), total=round(100 * (eq.iloc[-1] - 1), 1),
                        exposure=round(100 * float(x.ne(0).mean()), 0))
    return out


res = {k: rep(run(w)) for k, w in (("S3", reg), ("S3v", reg * vt), ("S3h", reg * cyc), ("S3hv", reg * cyc * vt))}
for k, v in res.items():
    print("MP_JSON", json.dumps({k: v}))
json.dump(res, open("experiments/out/crypto_btc_regime.json", "w"), indent=1)
