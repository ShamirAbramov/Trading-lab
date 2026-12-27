"""Round 3 (owner 27.12 "תמשיך הלאה בפיתוח"): does an S&P 500 low-volatility sleeve (sp500_slow.py LOWVOL: 20 members
with the lowest 63-session volatility, monthly, 0.10% a side, Dot's PIT data) make the combined paper book steadier?
PRE-REGISTERED: base = the book from 28.12 (30% BTC trend, 70% split 62.9/37.1 crypto limit / NY overnight, as
combo_btc_trend.py). +LOWVOL k = 20% or 30% of the account, the rest scaled down pro rata. Also SPY at 20% as a control.
Train 2017-2022, test 2023-01..2026-11, same metrics as combo_btc_trend.py."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_btc_trend as CB  # noqa: E402  (re-runs round 2, then exposes S, monthly, st)
import pandas as pd  # noqa: E402

L = pd.read_parquet(os.environ.get("SLOW_DAILY", "/tmp/sp/slow_daily.parquet"))
L.index = pd.to_datetime(L.index).tz_localize(None) if getattr(L.index, "tz", None) else pd.to_datetime(L.index)
S = CB.S.join(L, how="left").fillna(0.0)
base = S.crypto * 0.7 * 0.629 + S.ny * 0.7 * 0.371 + S.btc * 0.3
res = {}
for lab, k, col in (("base", 0.0, "LOWVOL"), ("lowvol20", 0.2, "LOWVOL"), ("lowvol30", 0.3, "LOWVOL"), ("spy20", 0.2, "SPY")):
    day = base * (1 - k) + S[col] * k
    res[lab] = dict(train=CB.st(CB.monthly(day[day.index.year <= 2022], "2017-01", "2022-12")),
                    test=CB.st(CB.monthly(day[day.index >= "2023-01-01"], "2023-01", "2026-11")))
mm = pd.DataFrame({c: CB.monthly(x[x.index >= "2023-01-01"], "2023-01", "2026-11")
                   for c, x in dict(base=base, lowvol=S.LOWVOL, spy=S.SPY).items()})
res["corr_test"] = mm.corr().round(2).to_dict()
for k, v in res.items():
    print("LV_JSON", json.dumps({k: v}), flush=True)
json.dump(res, open("experiments/out/combo_lowvol.json", "w"), indent=1)
