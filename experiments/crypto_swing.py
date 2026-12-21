"""Crypto opportunities over days, not minutes (owner 21.12: "לא נסחר כל יום, מנצל הזדמנויות במניות ובקריפטו").

PRE-REGISTERED 2026-12-21 ~01:45 UTC, before any result. Data: crypto_fetch.py (Bitstamp BTC/USD hourly from 2011;
Binance 1-hour bars for every USDT pair the archive keeps, delisted included). Daily bars = UTC days built from hours.
A coin with no bar (delisted) is sold at its last price. Cost: 0.10% per side (taker) + 0.05% slippage per side. Decisions at a day's close, trades at the NEXT day's close.
K1 BTC trend (Bitstamp, 2012+): hold BTC while its close is above its N-day average (N = 50, 100, 200), else cash.
   Choice of N on TRAIN 2012-2020 (best Sharpe); HOLD-OUT 2021-2026. Benchmark: buy and hold BTC.
K2 coin momentum (Binance, 2018+): every Monday, among coins with 30-day median daily dollar volume >= $5M and
   60+ days of history, buy the 5 with the best L-week return (L = 4, 12), hold a week; with and without a BTC
   trend filter (only invested when BTC > its 100-day average). Baseline: 5 random eligible coins, same rules.
K3 coin breakout (Binance, 2018+): buy a coin closing at a new D-day high (D = 20, 55) on volume >= 2x its 20-day
   median, sell when it closes under its D/2-day low; at most 5 at once, equal weight. Baseline: same entry count
   and holding days on random eligible coins at random days.
TRAIN 2018-2022 (K2, K3) / 2012-2020 (K1): one variant chosen per family by train Sharpe. HOLD-OUT 2023-2026
(K1: 2021-2026). PASS: hold-out weekly returns beat the baseline (3-week block bootstrap p < 0.05 after Bonferroni x3)
AND hold-out return > 0 AND max drawdown no worse than the benchmark's.
Money on ₪20,000 is reported per year and per trading day. Writes out/crypto_swing.json; prints CS_JSON lines.
Usage: crypto_swing.py --crypto-run RUN
"""
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daytrade_search as D  # noqa: E402

SIDE = 0.0015
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/crypto_swing.json", "w"), indent=1, default=str)
    print("CS_JSON " + json.dumps({k: v}, default=str), flush=True)


def stats(r):
    r = pd.Series(r).dropna()
    if len(r) < 10:
        return None
    eq = (1 + r).cumprod()
    yrs = len(r) / 365.0
    return dict(cagr=round(float(eq.iloc[-1] ** (1 / yrs) - 1), 3), maxdd=round(float((eq / eq.cummax() - 1).min()), 3),
                sharpe=round(float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0, 2),
                total=round(float(eq.iloc[-1] - 1), 3))


def wk_boot(a, b, k=3):
    d = (pd.Series(a) - pd.Series(b)).dropna()
    w = d.groupby(d.index.to_period("W")).sum()
    p = D.boot(w.values)
    return None if p is None else min(1.0, p * k)


def daily_from_hours(h, col="close"):
    h = h.copy()
    h["d"] = h["t"].dt.floor("D").dt.tz_localize(None)
    agg = h.groupby(["symbol", "d"]).agg(close=("close", "last"), high=("high", "max"), low=("low", "min"),
                                         qvol=("qvol", "sum"), n=("close", "size")).reset_index()
    return agg[agg["n"] >= 20]


def k1(btc):
    b = btc.set_index(btc["t"].dt.floor("D").dt.tz_localize(None))["close"].groupby(level=0).last()
    r = b.pct_change()
    out = {}
    for n in (50, 100, 200):
        inpos = (b > b.rolling(n).mean()).astype(float).shift(1)          # decided at close t, held from t+1 close
        trade = inpos.diff().abs().fillna(0)
        out[n] = inpos * r - trade * SIDE
    tr = {n: stats(s[(s.index.year >= 2012) & (s.index.year <= 2020)]) for n, s in out.items()}
    best = max(tr, key=lambda n: tr[n]["sharpe"])
    ho = out[best][out[best].index.year >= 2021]
    bh = r[r.index.year >= 2021]
    p = wk_boot(ho, bh)
    st, sb = stats(ho), stats(bh)
    emit("K1", dict(train=tr, chosen=best, hold=st, hold_btc=sb, p_bonf_vs_btc=p,
                    passed=bool(p is not None and p < 0.05 and st["total"] > 0 and st["maxdd"] >= sb["maxdd"])))


def panel(h1):
    dly = daily_from_hours(h1)
    C = dly.pivot(index="d", columns="symbol", values="close").sort_index()
    Q = dly.pivot(index="d", columns="symbol", values="qvol").reindex_like(C)
    H = dly.pivot(index="d", columns="symbol", values="high").reindex_like(C)
    L = dly.pivot(index="d", columns="symbol", values="low").reindex_like(C)
    elig = (Q.rolling(30, min_periods=20).median() >= 5e6) & (C.notna().cumsum() >= 60)
    return C, H, L, Q, elig


def k2(C, elig):
    R = C.pct_change(fill_method=None)
    btc = C["BTCUSDT"]
    trend = (btc > btc.rolling(100).mean())
    rng = np.random.default_rng(0)
    res = {}
    mondays = [d for d in C.index if d.weekday() == 0]
    for L in (4, 12):
        mom = C / C.shift(7 * L) - 1
        for filt in (False, True):
            rs, rb = pd.Series(0.0, index=C.index), pd.Series(0.0, index=C.index)
            for i, d in enumerate(mondays[:-1]):
                nxt = mondays[i + 1]
                if filt and not bool(trend.get(d, False)):
                    continue
                pool = elig.loc[d][elig.loc[d]].index
                m = mom.loc[d, pool].dropna()
                if len(m) < 10:
                    continue
                top = m.nlargest(5).index
                rnd = rng.choice(np.array(m.index), size=5, replace=False)
                span = R.loc[d:nxt].iloc[2:]                              # enter at the close after d
                for s, names in ((rs, top), (rb, rnd)):
                    s.loc[span.index] += span[list(names)].fillna(0.0).clip(lower=-0.95).mean(axis=1)
                    if len(span):
                        s.loc[span.index[0]] -= 2 * SIDE
            res[f"L{L}_filt{int(filt)}"] = (rs, rb)
    tr = {k: stats(v[0][(v[0].index.year >= 2018) & (v[0].index.year <= 2022)]) for k, v in res.items()}
    best = max(tr, key=lambda k: tr[k]["sharpe"])
    rs, rb = res[best]
    ho, hb = rs[rs.index.year >= 2023], rb[rb.index.year >= 2023]
    p = wk_boot(ho, hb)
    st, sb = stats(ho), stats(hb)
    btc_r = C["BTCUSDT"].pct_change()
    emit("K2", dict(train=tr, chosen=best, hold=st, hold_random=sb, hold_btc=stats(btc_r[btc_r.index.year >= 2023]),
                    p_bonf_vs_random=p, passed=bool(p is not None and p < 0.05 and st["total"] > 0)))


def k3(C, H, L, Q, elig):
    R = C.pct_change(fill_method=None)
    rng = np.random.default_rng(1)
    res = {}
    vmed = Q.rolling(20, min_periods=15).median().shift(1)
    for Dd in (20, 55):
        hi = C.rolling(Dd).max().shift(1)
        lo = C.rolling(Dd // 2).min().shift(1)
        sig = (C > hi) & (Q >= 2 * vmed) & elig
        rs, rb = pd.Series(0.0, index=C.index), pd.Series(0.0, index=C.index)
        open_, open_r = {}, {}
        idx = list(C.index)
        for i, d in enumerate(idx[:-1]):
            nd = idx[i + 1]
            for book, ser in ((open_, rs), (open_r, rb)):
                if book:
                    ser.loc[nd] += np.mean([max(-0.95, R.at[nd, s]) if pd.notna(R.at[nd, s]) else 0.0
                                            for s in book]) * len(book) / 5
            for s in [s for s in open_ if (pd.isna(C.at[d, s]) or C.at[d, s] < lo.at[d, s])]:
                open_.pop(s)
                rs.loc[nd] -= SIDE / 5
            for s, left in list(open_r.items()):
                open_r[s] = left - 1
                if open_r[s] <= 0:
                    open_r.pop(s)
                    rb.loc[nd] -= SIDE / 5
            new = [s for s in sig.columns[sig.loc[d].values] if s not in open_][: 5 - len(open_)]
            for s in new:
                open_[s] = 1
                rs.loc[nd] -= SIDE / 5
                pool = elig.loc[d][elig.loc[d]].index
                if len(open_r) < 5 and len(pool):
                    rnd = pool[rng.integers(len(pool))]
                    if rnd not in open_r:
                        open_r[rnd] = int(rng.integers(5, 30))
                        rb.loc[nd] -= SIDE / 5
        res[f"D{Dd}"] = (rs, rb)
    tr = {k: stats(v[0][(v[0].index.year >= 2018) & (v[0].index.year <= 2022)]) for k, v in res.items()}
    best = max(tr, key=lambda k: tr[k]["sharpe"])
    rs, rb = res[best]
    ho, hb = rs[rs.index.year >= 2023], rb[rb.index.year >= 2023]
    p = wk_boot(ho, hb)
    st, sb = stats(ho), stats(hb)
    emit("K3", dict(train=tr, chosen=best, hold=st, hold_random=sb, p_bonf_vs_random=p,
                    passed=bool(p is not None and p < 0.05 and st["total"] > 0)))


def main():
    d = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    if os.path.exists(os.path.join(d, "btc_bitstamp_1h.parquet")):
        k1(pd.read_parquet(os.path.join(d, "btc_bitstamp_1h.parquet")))
    h1 = pd.read_parquet(os.path.join(d, "crypto_1h.parquet"), columns=["symbol", "t", "high", "low", "close", "qvol"])
    C, H, L, Q, elig = panel(h1)
    del h1
    emit("panel", dict(coins=int(C.shape[1]), days=int(C.shape[0]), first=str(C.index[0].date()),
                       eligible_mean=round(float(elig.sum(axis=1).mean()), 1)))
    k2(C, elig)
    k3(C, H, L, Q, elig)


if __name__ == "__main__":
    main()
