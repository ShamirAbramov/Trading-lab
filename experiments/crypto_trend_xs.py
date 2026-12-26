"""Crypto trend and momentum on a daily turnover universe (owner 26.12 "תמשיך לפתח את אסטרטגיות המסחר").
PRE-REGISTERED before any result (no tuning): every rule below is a textbook default, fixed now.
Data: Binance 1h bars, 715 USDT pairs, 2017-08 -> 2026-11 (/tmp/dl/cr/crypto_1h.parquet), resampled to UTC days.
Universe each day: top 30 pairs by trailing 30-day USD turnover (prior days only), excluding stablecoins and
leveraged tokens; a pair needs 60 prior days. No fixed list.
Regime: BTC close above its 100-day average (prior close) -> risk on; else cash (owner 21.12: adapt to the market).
  S1 breakout  long a coin when its close makes a 20-day high; exit when it closes at a 10-day low or regime turns
               off; equal weight 1/10 per position, at most 10 (the rest cash). Trades at the NEXT day's open.
  S2 momentum  every Monday, hold the 5 universe coins with the best 28-day return (only those > 0), equal weight;
               regime off -> cash. Trades at the Monday open.
  S3 BTC trend hold BTC when regime on, else cash.
  B  buy and hold BTC.
Costs 0.25% a side (taker + slippage), stress 0.5%. Train 2018-2022 (reported, nothing chosen on it), test 2023-01 to
2026-11. Months: calendar months, the account marked at each day's close.
LIMIT: Binance listing set as downloaded (pairs delisted before the download may be missing: survivorship); Israeli
users would trade on another exchange with its own fees."""
import json
import numpy as np, pandas as pd

h = pd.read_parquet("/tmp/dl/cr/crypto_1h.parquet", columns=["t", "open", "high", "low", "close", "qvol", "symbol"])
h["d"] = h.t.dt.floor("D")
d = h.groupby(["symbol", "d"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                   close=("close", "last"), qv=("qvol", "sum")).reset_index()
del h
STABLE = {"USDC", "BUSD", "TUSD", "USDP", "DAI", "FDUSD", "PAX", "USDS", "EUR", "GBP", "AEUR", "UST", "USDE", "XUSD", "BFUSD"}
base = d.symbol.str.replace("USDT$", "", regex=True)
bad = base.isin(STABLE) | base.str.endswith(("UP", "DOWN", "BULL", "BEAR"))
d = d[~bad & d.symbol.str.endswith("USDT")]
C = d.pivot(index="d", columns="symbol", values="close").sort_index()
O = d.pivot(index="d", columns="symbol", values="open").reindex(C.index)
QV = d.pivot(index="d", columns="symbol", values="qv").reindex(C.index)
age = C.notna().cumsum()
adv = QV.rolling(30, min_periods=20).mean().shift(1)
rank = adv.where(age.shift(1) >= 60).rank(axis=1, ascending=False)
univ = rank <= 30
btc = C["BTCUSDT"]
regime = (btc.shift(1) > btc.rolling(100).mean().shift(1))


def run(weights, cost):
    """weights decided with info up to day t-1 close, traded at day t open. Returns daily account returns."""
    w = weights.fillna(0.0)
    turn = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
    ro = (O.shift(-1) / O - 1).fillna(0.0)
    gross = (w * ro).sum(axis=1)
    return gross - turn * cost


hi20 = C.rolling(20).max()
lo10 = C.rolling(10).min()
entry = (C >= hi20) & univ.shift(-0).fillna(False)
exitc = (C <= lo10)
ST = np.zeros(C.shape, dtype=bool)
pos = np.zeros(C.shape[1], dtype=bool)
E, X = entry.fillna(False).values, exitc.fillna(False).values
CV = C.values
RG = regime.values
for i in range(len(C)):
    if not RG[i]:
        pos[:] = False
    else:
        pos &= ~X[i]
        new = E[i] & ~pos
        room = 10 - pos.sum()
        if room > 0 and new.any():
            idx = np.where(new)[0]
            strength = (CV[i, idx] / CV[max(0, i - 20), idx])
            pos[idx[np.argsort(-np.nan_to_num(strength))[:room]]] = True
    ST[i] = pos
w1 = (pd.DataFrame(ST, index=C.index, columns=C.columns).astype(float) / 10).shift(1)                      # decided at close t, held from open t+1

mom = C / C.shift(28) - 1
W2 = np.zeros(C.shape)
cur = None
for i, t in enumerate(C.index):
    if t.weekday() == 0 or cur is None:
        if i == 0 or not regime.iloc[i]:
            cur = pd.Series(0.0, index=C.columns)
        else:
            m = mom.iloc[i - 1].where(univ.iloc[i - 1])
            top = m[m > 0].nlargest(5)
            cur = pd.Series(0.0, index=C.columns)
            if len(top):
                cur[top.index] = 1.0 / 5
    if not regime.iloc[i]:
        cur = pd.Series(0.0, index=C.columns)
    W2[i] = cur.values
w2 = pd.DataFrame(W2, index=C.index, columns=C.columns)
w3 = pd.DataFrame(0.0, index=C.index, columns=C.columns)
w3["BTCUSDT"] = regime.astype(float)
wb = pd.DataFrame(0.0, index=C.index, columns=C.columns)
wb["BTCUSDT"] = 1.0


def report(r):
    out = {}
    for lab, lo, hi in (("train", "2018-01-01", "2023-01-01"), ("test", "2023-01-01", "2026-12-01")):
        x = r[(r.index >= lo) & (r.index < hi)]
        eq = (1 + x).cumprod()
        mon = (1 + x).groupby(x.index.strftime("%Y-%m")).prod() - 1
        dd = (eq / eq.cummax() - 1).min()
        out[lab] = dict(month_mean=round(100 * mon.mean(), 2), month_median=round(100 * mon.median(), 2),
                        worst=round(100 * mon.min(), 2), pos=round(100 * (mon > 0).mean()), max_dd=round(100 * dd, 1),
                        total=round(100 * (eq.iloc[-1] - 1), 1))
    return out


res = {}
for name, w in (("S1_breakout", w1), ("S2_momentum", w2), ("S3_btc_trend", w3), ("B_btc_hold", wb)):
    res[name] = {f"cost{c}": report(run(w, c / 100)) for c in (0.25, 0.5)}
    print("MP_JSON", json.dumps({name: res[name]}), flush=True)
json.dump(res, open("experiments/out/crypto_trend_xs.json", "w"), indent=1)
