"""A system that learns from its failures (owner 22.12: "אימון מסיבי ורציני על כל מה שהצלחנו למשוך למאגר ... מערכת
שלומדת מהכשלונות"). Research loop, not a live change.

PRE-REGISTERED 2026-12-22 ~14:55 UTC, before any result.
Trades: every trade of a method over all our history, each with features known BEFORE entry (coin's last bar, 1h and
24h move, 24h volatility, volume vs normal, hour, weekday, BTC's last bar and 24h move, and the method's own recent
record: share of losers and average result of the last 20 trades closed before this entry, any coin).
  --source t1  crypto resting-limit catcher (strict fills, x3% tp4% sl8% 6h), Binance 5-min, top 50 coins 2017-2026
  --source c6  crypto flush: one 5-min bar down >= 5% on >= 10x the previous day's median volume; buy the next open,
               +5% target, -4% stop, 30 minutes; 0.10% fee a side
Each trade has a TWIN: same coin, same bar of a random one of its previous 10 days, same exits (random timing).
Learner: walk-forward by year. For test year Y (2020..2026) a gradient-boosted model (depth 3, 200 trees, leaves of
>= 200 trades) is trained on all trades closed before Y and predicts each trade's net result; the trade is taken only
if the prediction is above 0 (a predicted failure is skipped). Nothing from year Y is seen before it is traded.
Checks: (1) PLACEBO: the same learner on the twins (random entries) must NOT find an edge; (2) random filters that keep
the same share of trades each year (200 draws): percentile; (3) by the owner's yardstick: average month, worst month,
drawdown on 2023-01..2026-11, 3 slots a day as the paper book.
"Learns from failures" = filtered hold-out average month above the unfiltered one, above the 95th percentile of random
filters, AND the placebo gains nothing (its filtered month not above its unfiltered one by more than half the real gain).
Usage: failure_learner.py --crypto-run RUN --source t1|c6
"""
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], check=False)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

D = MP.D
FEE = 0.001
FEATS = ["hour", "weekday", "prev_bar", "ret_1h", "ret_24h", "vol_24h", "vol_ratio", "btc_prev", "btc_24h",
         "own_lose20", "own_avg20"]


def exits(o, h, l, c, k_entry, e, tp, sl, hold, same_bar_low=None):
    n = len(c)
    if same_bar_low is not None and same_bar_low <= e * (1 - sl):
        return -sl - 0.001, k_entry
    j, last = k_entry + 1 if same_bar_low is not None else k_entry, min(n - 1, k_entry + hold)
    while j <= last:
        if l[j] <= e * (1 - sl):
            return min(e * (1 - sl), o[j]) / e - 1, j
        if h[j] >= e * (1 + tp):
            return tp, j
        j += 1
    return c[last] / e - 1, last


def feats_at(k, o, c, v, vol24, vmed):
    return dict(prev_bar=c[k - 1] / o[k - 1] - 1, ret_1h=c[k - 1] / c[k - 13] - 1, ret_24h=c[k - 1] / c[k - 289] - 1,
                vol_24h=vol24[k - 1], vol_ratio=v[k - 1] / vmed[k - 1] if vmed[k - 1] else np.nan)


def trades(cr, source):
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"), columns=["symbol", "t", "open", "high", "low", "close", "volume"])
    m5["t"] = pd.to_datetime(m5["t"])
    if m5["t"].dt.tz is not None:
        m5["t"] = m5["t"].dt.tz_localize(None)
    m5 = m5.sort_values(["symbol", "t"])
    btc = m5[m5["symbol"] == "BTCUSDT"].set_index("t")["close"]
    btc_prev, btc_24h = btc.pct_change(), btc.pct_change(288)
    rng = np.random.default_rng(0)
    rows = []
    for sym, g in m5.groupby("symbol", sort=False):
        o, h, l, c, v = (g[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
        t = g["t"].values
        n, busy = len(c), -1
        r5 = np.r_[np.nan, c[1:] / c[:-1] - 1]
        vol24 = pd.Series(r5).rolling(288, min_periods=200).std().values
        vmed = pd.Series(v).rolling(288, min_periods=200).median().values
        if source == "t1":
            cand = np.nonzero(l[1:] <= c[:-1] * 0.97 * 0.997)[0] + 1
        else:
            prevmed = np.r_[np.nan, vmed[:-1]]
            cand = np.nonzero((c / o - 1 <= -0.05) & (v >= 10 * prevmed))[0]
        for k in cand:
            if k <= busy or k < 3000 or k >= n - 80:
                continue
            if source == "t1":
                e = min(c[k - 1] * 0.97, o[k])
                r, j = exits(o, h, l, c, k, e, 0.04, 0.08, 72, same_bar_low=l[k])
                kf = k                                   # features from bars before the fill bar
            else:
                e = o[k + 1] * 1.001                     # next open, 0.1% slippage
                r, j = exits(o, h, l, c, k + 1, e, 0.05, 0.04, 6)
                kf = k + 1                               # the signal bar itself is known at entry
            busy = j
            kk = k - 288 * int(rng.integers(1, 11))
            if kk < 300:
                continue
            ee = c[kk]
            rr, _ = exits(o, h, l, c, kk + 1, ee, *((0.04, 0.08, 72) if source == "t1" else (0.05, 0.04, 6)))
            base = dict(sym=sym, t=t[k], close_t=t[j])
            rows.append(dict(base, kind="real", net=r - 2 * FEE, t_prev=t[kf - 1], **feats_at(kf, o, c, v, vol24, vmed)))
            rows.append(dict(base, kind="twin", net=rr - 2 * FEE, t_prev=t[kk], close_t=t[min(n - 1, kk + 72)],
                             **feats_at(kk + 1, o, c, v, vol24, vmed)))
    df = pd.DataFrame(rows)
    df["t"], df["close_t"], df["t_prev"] = (pd.to_datetime(df[x]) for x in ("t", "close_t", "t_prev"))
    df["btc_prev"] = btc_prev.reindex(df["t_prev"].values).values
    df["btc_24h"] = btc_24h.reindex(df["t_prev"].values).values
    df["hour"], df["weekday"], df["y"] = df["t"].dt.hour, df["t"].dt.weekday, df["t"].dt.year
    df["d"] = df["t"].dt.normalize()
    out = []
    for kind, g in df.groupby("kind"):                  # the method's own recent record, from trades already closed
        g = g.sort_values("t").copy()
        closed = g.sort_values("close_t")[["close_t", "net"]].reset_index(drop=True)
        cum_n = np.arange(1, len(closed) + 1)
        idx = np.searchsorted(closed["close_t"].values, g["t"].values, side="left")
        nets = closed["net"].values
        lose20, avg20 = [], []
        for i in idx:
            w = nets[max(0, i - 20):i]
            lose20.append((w < 0).mean() if len(w) else np.nan)
            avg20.append(w.mean() if len(w) else np.nan)
        g["own_lose20"], g["own_avg20"] = lose20, avg20
        out.append(g)
    return pd.concat(out)


def month_stats(df):
    if df.empty:
        return dict(avg_month=0.0, worst_month=0.0, max_dd=0.0, n=0)
    s = df.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["net"].sum() / 3
    m = MP.months(s.clip(lower=-1), "2023-01", "2026-11")
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3), n=int(len(df)),
                net_per_trade=round(float(df["net"].mean()), 5))


def walk_forward(g):
    g = g.copy()
    g["pred"] = np.nan
    for Y in range(2020, 2027):
        tr = g[g["close_t"] < pd.Timestamp(f"{Y}-01-01")]
        te = g["y"] == Y
        if len(tr) < 1000 or not te.any():
            continue
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, random_state=0)
        m.fit(tr[FEATS], tr["net"])
        g.loc[te, "pred"] = m.predict(g.loc[te, FEATS])
    return g


def report(g, label):
    ho = g[g["y"] >= 2023]
    keep = ho["pred"] > 0
    unf, fil = month_stats(ho), month_stats(ho[keep])
    rng = np.random.default_rng(1)
    rnd = []
    for _ in range(200):
        mask = pd.Series(False, index=ho.index)
        for y, gy in ho.groupby("y"):
            share = float((gy["pred"] > 0).mean())
            mask.loc[gy.index] = rng.random(len(gy)) < share
        rnd.append(month_stats(ho[mask])["avg_month"])
    by_year = {int(y): dict(n=int(len(gy)), kept=round(float((gy["pred"] > 0).mean()), 3),
                            all_net=round(float(gy["net"].mean()), 5),
                            kept_net=round(float(gy.loc[gy["pred"] > 0, "net"].mean()), 5) if (gy["pred"] > 0).any() else None,
                            skipped_net=round(float(gy.loc[gy["pred"] <= 0, "net"].mean()), 5) if (gy["pred"] <= 0).any() else None)
               for y, gy in g[g["pred"].notna()].groupby("y")}
    res = dict(unfiltered=unf, learned=fil, kept_share=round(float(keep.mean()), 3),
               random_filter_percentile=round(float((np.array(rnd) < fil["avg_month"]).mean()), 3), by_year=by_year)
    MP.emit(label, res)
    return res


def main():
    src = D.arg("--source", "t1")
    cr = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    df = trades(cr, src)
    MP.emit("data", dict(source=src, real=int((df["kind"] == "real").sum()), twins=int((df["kind"] == "twin").sum()),
                         years={int(y): int(n) for y, n in df[df["kind"] == "real"]["y"].value_counts().sort_index().items()}))
    real = report(walk_forward(df[df["kind"] == "real"]), f"{src}_real")
    plac = report(walk_forward(df[df["kind"] == "twin"]), f"{src}_placebo_twins")
    gain = real["learned"]["avg_month"] - real["unfiltered"]["avg_month"]
    pgain = plac["learned"]["avg_month"] - plac["unfiltered"]["avg_month"]
    MP.emit("verdict", dict(source=src, real_gain_per_month=round(gain, 4), placebo_gain_per_month=round(pgain, 4),
                            learns_from_failures=bool(gain > 0 and real["random_filter_percentile"] >= 0.95 and pgain <= gain / 2),
                            reaches_6pct=bool(real["learned"]["avg_month"] >= 0.06 and real["learned"]["worst_month"] >= -0.20)))


if __name__ == "__main__":
    main()
