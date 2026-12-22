"""Adapt to the market state (owner 21.12: "מתאימים את עצמנו כל פעם בהתאם לשוק"), applied to the closest path so far:
the crypto resting-limit flush catcher T1 (experiments/monthly_paths.py, strict fills). Strict T1 made +8.1% (2023),
+7.2% (2024) a month and then ~0 in 2025-2026. Question: does a market-state switch, fixed in advance, keep the good
years and skip the bad ones?

PRE-REGISTERED 2026-12-22 ~06:50 UTC, before any result. T1 strict (pen 0.3%, same-bar stop), the same 24 variants.
A state is read from DAILY closes up to the day BEFORE the trade day (no look-ahead); the method trades only on days
the state is on (cash otherwise). States:
  S0 always on (reference)
  S1 BTC 30-day realised volatility above its own trailing 365-day median (busy market)
  S2 BTC close above its 200-day average (bull market)
  S3 breadth: more than half of the coins that have 50 days of history close above their 50-day average
  S4 S1 and S2
  S5 the method's own last 60 days (same variant) summed above zero (it has been working lately)
Variant x state chosen on TRAIN 2017-2022 only (best average month), judged on 2023-01..2026-11 only.
The baseline is the method's twin (same coin, same bar, a random previous day), switched by the same state.
PASS (owner's yardstick): hold-out average month >= 6%, beats the twin (p < 0.05, Bonferroni x6 states),
worst month no worse than -20%. Also reported: every state's hold-out with the train-chosen variant, by year.
Usage: regime_t1.py --crypto-run RUN
"""
import os
import sys

ARGV = sys.argv[1:]
sys.argv[1:] = ARGV + ["--pen", "0.003", "--same-bar-stop", "1"]   # strict fills (the flag needs a value after it)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = MP.D


def daily_closes(cr):
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"), columns=["symbol", "t", "close"])
    m5["d"] = pd.to_datetime(m5["t"])
    if getattr(m5["d"].dt, "tz", None) is not None:
        m5["d"] = m5["d"].dt.tz_localize(None)
    m5["d"] = m5["d"].dt.normalize()
    return m5.groupby(["d", "symbol"])["close"].last().unstack()


def states(dc):
    btc = dc["BTCUSDT"].dropna()
    r = np.log(btc).diff()
    vol = r.rolling(30).std()
    s1 = vol > vol.rolling(365, min_periods=200).median()
    s2 = btc > btc.rolling(200).mean()
    ma50 = dc.rolling(50, min_periods=50).mean()
    above, have = (dc > ma50).sum(axis=1), ma50.notna().sum(axis=1)
    s3 = (above / have.replace(0, np.nan)) > 0.5
    out = dict(S1=s1, S2=s2, S3=s3, S4=s1 & s2)
    # known after the day's close -> usable the NEXT day
    return {k: v.reindex(dc.index).fillna(False).shift(1, fill_value=False).astype(bool) for k, v in out.items()}


def main():
    cr = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    captured, judge = {}, MP.judge
    MP.judge = lambda name, cands, k=3: captured.update(cands)     # take T1's per-day series, judge here instead
    MP.t1(cr)
    st = states(daily_closes(cr))
    full = {}
    for v, (s, b) in captured.items():
        full[f"{v}|S0"] = (s, b)
        for k, on in st.items():
            m = on.reindex(s.index).fillna(False).values
            mb = on.reindex(b.index).fillna(False).values
            full[f"{v}|{k}"] = (s[m], b[mb])
        own = s.reindex(pd.date_range(s.index.min(), s.index.max())).fillna(0.0)
        on5 = (own.rolling(60).sum() > 0).shift(1, fill_value=False)
        full[f"{v}|S5"] = (s[on5.reindex(s.index).fillna(False).values], b[on5.reindex(b.index).fillna(False).values])
    tr = {n: float(MP.months(s[s.index.year <= 2022], "2017-01", "2022-12").mean()) for n, (s, b) in full.items()}
    # every state with its own train-best variant, so the owner sees which kind of switch helps at all
    per_state = {}
    for st_name in ["S0", "S1", "S2", "S3", "S4", "S5"]:
        names = [n for n in full if n.endswith("|" + st_name)]
        best = max(names, key=tr.get)
        s = full[best][0]
        allm = MP.months(s, "2017-01", "2026-11")
        hm = MP.months(s[s.index.year >= 2023], "2023-01", "2026-11")
        per_state[st_name] = dict(variant=best.split("|")[0], train_avg_month=round(tr[best], 4),
                                  hold_avg_month=round(float(hm.mean()), 4), hold_worst=round(float(hm.min()), 4),
                                  days_on_hold=int((s.index.year >= 2023).sum()),
                                  by_year={int(y): round(float(g.mean()), 4) for y, g in allm.groupby(allm.index.year)})
    MP.emit("per_state", per_state)
    judge("T1_regime_switch", full, k=6)


if __name__ == "__main__":
    main()
