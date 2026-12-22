"""Crypto timing model as a method of its own (follow-up of failure_learner.py: its placebo learner picked better
random-time crypto entries every year 2020-2026). Owner 22.12: "אימון מסיבי ... מערכת שלומדת מהכשלונות".

PRE-REGISTERED 2026-12-22 ~16:05 UTC, before any result. Binance 5-minute bars, top 50 coins incl. dead ones.
Decision grid (fixed, not the twins): every coin at 00:00, 06:00, 12:00 and 18:00 UTC. Trade: buy at that bar's close,
+4% target, -8% stop, out after 6 hours, 0.10% fee a side + 0.05% slippage a side. Features (known at the decision):
coin's last bar, 1h, 24h and 7d move, 24h volatility, volume vs its 24h median, hour, weekday, BTC's 1h and 24h move,
share of the 50 coins up over the last 24h (breadth).
Model: walk-forward by year (train on all earlier years, test year Y = 2020..2026), gradient boosting (depth 3, 200
trees, leaves >= 500). At each decision time take at most the 3 coins with the highest prediction, only if the
prediction is above +0.3% (to clear costs); each a third of the account. Months on 2023-01..2026-11: average, worst,
drawdown; and the same grid with 3 random coins at each decision time (baseline), and the model trained on shuffled
results (placebo). PASS (owner's yardstick): hold-out average month >= 6%, worst month >= -20%, beats the random
baseline every year 2023-2026, and the placebo does not beat the baseline. Otherwise the closest is reported.
Usage: crypto_ml_timing.py --crypto-run RUN"""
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
COST = 2 * (0.001 + 0.0005)
FE = ["prev_bar", "ret_1h", "ret_24h", "ret_7d", "vol_24h", "vol_ratio", "hour", "weekday", "btc_1h", "btc_24h", "breadth"]


def build(cr):
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"), columns=["symbol", "t", "open", "high", "low", "close", "volume"])
    m5["t"] = pd.to_datetime(m5["t"])
    if m5["t"].dt.tz is not None:
        m5["t"] = m5["t"].dt.tz_localize(None)
    m5 = m5.sort_values(["symbol", "t"])
    rows = []
    for sym, g in m5.groupby("symbol", sort=False):
        o, h, l, c, v = (g[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
        t = pd.to_datetime(g["t"].values)
        n = len(c)
        r5 = np.r_[np.nan, c[1:] / c[:-1] - 1]
        vol24 = pd.Series(r5).rolling(288, min_periods=200).std().values
        vmed = pd.Series(v).rolling(288, min_periods=200).median().values
        dec = np.nonzero((t.minute == 55) & (np.isin(t.hour, [23, 5, 11, 17])))[0]   # the bar that closes at 00/06/12/18
        for k in dec:
            if k < 2016 or k + 73 >= n:
                continue
            e = c[k]
            r, j = None, k + 1
            while j <= k + 72:
                if l[j] <= e * 0.92:
                    r = min(e * 0.92, o[j]) / e - 1
                    break
                if h[j] >= e * 1.04:
                    r = 0.04
                    break
                j += 1
            if r is None:
                r = c[k + 72] / e - 1
            ts = t[k] + pd.Timedelta(minutes=5)
            rows.append(dict(sym=sym, t=ts, net=r - COST, prev_bar=c[k] / o[k] - 1, ret_1h=c[k] / c[k - 12] - 1,
                             ret_24h=c[k] / c[k - 288] - 1, ret_7d=c[k] / c[k - 2016] - 1, vol_24h=vol24[k],
                             vol_ratio=v[k] / vmed[k] if vmed[k] else np.nan, hour=ts.hour, weekday=ts.weekday()))
    df = pd.DataFrame(rows)
    btc = df[df["sym"] == "BTCUSDT"].set_index("t")[["ret_1h", "ret_24h"]].rename(columns={"ret_1h": "btc_1h", "ret_24h": "btc_24h"})
    df = df.join(btc, on="t")
    df["breadth"] = df.groupby("t")["ret_24h"].transform(lambda x: (x > 0).mean())
    df["y"] = df["t"].dt.year
    return df


def walk(df, shuffle=False):
    df = df.copy()
    df["pred"] = np.nan
    rng = np.random.default_rng(9)
    for Y in range(2020, 2027):
        tr = df[df["y"] < Y]
        if len(tr) < 5000:
            continue
        y = tr["net"].values.copy()
        if shuffle:
            for yy in tr["y"].unique():
                idx = np.where(tr["y"].values == yy)[0]
                y[idx] = rng.permutation(y[idx])
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=500, random_state=0)
        m.fit(tr[FE], y)
        te = df["y"] == Y
        df.loc[te, "pred"] = m.predict(df.loc[te, FE])
    return df[df["pred"].notna()]


def book(sel):
    """3 slots of a third each per decision time; a 6-hour trade ends before the next decision."""
    per = sel.groupby("t")["net"].sum() / 3
    day = per.groupby(per.index.normalize()).apply(lambda x: float(np.prod(1 + x) - 1))
    return day


def months(day, a="2023-01", b="2026-11"):
    m = (1 + day).groupby(day.index.to_period("M")).prod() - 1
    return m.reindex(pd.period_range(a, b, freq="M"), fill_value=0.0)


def summary(day, label):
    m = months(day)
    eq = (1 + m).cumprod()
    allm = months(day, "2020-01", "2026-11")
    return dict(label=label, avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3),
                by_year={int(y): round(float(g.mean()), 4) for y, g in allm.groupby(allm.index.year)})


def main():
    df = build(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))
    MP.emit("data", dict(decisions=int(df["t"].nunique()), rows=int(len(df)), coins=int(df["sym"].nunique()),
                         net_all=round(float(df["net"].mean()), 5)))
    out = {}
    for label, g in (("model", walk(df)), ("placebo_shuffled", walk(df, True))):
        sel = g[g["pred"] > 0.003].sort_values("pred", ascending=False).groupby("t").head(3)
        out[label] = summary(book(sel), label)
        out[label]["trades"] = int(len(sel))
        out[label]["net_per_trade"] = round(float(sel["net"].mean()), 5) if len(sel) else None
        MP.emit(label, out[label])
    g = walk(df)
    rnd = g.sample(frac=1, random_state=0).groupby("t").head(3)
    out["random"] = summary(book(rnd), "random 3 coins")
    out["random"]["net_per_trade"] = round(float(rnd["net"].mean()), 5)
    MP.emit("random", out["random"])
    beat = all(out["model"]["by_year"].get(y, -9) > out["random"]["by_year"].get(y, 9) for y in (2023, 2024, 2025, 2026))
    MP.emit("verdict", dict(passed=bool(out["model"]["avg_month"] >= 0.06 and out["model"]["worst_month"] >= -0.20 and beat
                                        and out["placebo_shuffled"]["avg_month"] <= out["random"]["avg_month"]),
                            beats_random_every_year=bool(beat)))


if __name__ == "__main__":
    main()
