"""Learn from failures, Tel Aviv (owner 22.12: "אימון מסיבי ... מערכת שלומדת מהכשלונות"; "תאמן מה שאפשר בנתיים").

PRE-REGISTERED 2026-12-22 ~15:20 UTC, before any result.
Trades: every past day the robot's Tel Aviv rule would have fired (tradinglab/ml_tase.samples: dual-listed stocks
that open 0.75%-4% away from the New York price; open->close, costs included), on ~20 years of Yahoo daily bars
(as far back as each pair has data). Features are the live model's 16 (all known at the 10:00 open: gap size, side,
New York and Tel Aviv last-day moves, volatility, FX, turnover, the stock's own hit rate and recent record, ...).
Learner: walk-forward by year. For test year Y a gradient-boosted model (depth 3, 200 trees, leaves >= 50 trades) is
trained on all earlier years and predicts each trade's result; the trade is taken only if the prediction is above 0.
Day result = average of the day's taken trades (the robot splits the account among them); month = sum of its days.
Checks: (1) PLACEBO: the same learner trained on SHUFFLED results (outcomes permuted within each training year) must
not gain; (2) random filters with the same kept share per year (200 draws); (3) owner's yardstick on 2023-01..2026-11:
average month, worst month, drawdown. "Learns from failures" = hold-out average month above unfiltered, above the
95th percentile of random filters, and the placebo gains at most half as much.
Usage: failure_learner_ta.py"""
import os
import subprocess
import sys
from datetime import datetime, timezone

subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "pandas", "numpy"], check=False)
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
import json  # noqa: E402

OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/failure_learner_ta.json", "w"), indent=1, default=str)
    print("MP_JSON " + json.dumps({k: v}, default=str), flush=True)


def months(df):
    if df.empty:
        return pd.Series(dtype=float)
    day = df.groupby("day")["ret"].mean() / 100
    day.index = pd.to_datetime(day.index)
    m = day.groupby(day.index.to_period("M")).sum()
    return m.reindex(pd.period_range("2023-01", "2026-11", freq="M"), fill_value=0.0)


def stats(df):
    m = months(df)
    if m.empty:
        return dict(avg_month=0.0, n=0)
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3), n=int(len(df)),
                ret_per_trade_pct=round(float(df["ret"].mean()), 3), win=round(float((df["ret"] > 0).mean()), 3))


def walk(df, shuffle=False):
    df = df.copy()
    df["pred"] = np.nan
    rng = np.random.default_rng(3)
    feats = ml_tase.FEATS
    for Y in sorted(df["y"].unique()):
        tr = df[df["y"] < Y]
        if len(tr) < 300:
            continue
        target = tr["ret"].values.copy()
        if shuffle:
            for y in tr["y"].unique():
                idx = np.where(tr["y"].values == y)[0]
                target[idx] = rng.permutation(target[idx])
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=50, random_state=0)
        m.fit(tr[feats], target)
        te = df["y"] == Y
        df.loc[te, "pred"] = m.predict(df.loc[te, feats])
    return df


def report(df, label):
    ho = df[(df["y"] >= 2023) & df["pred"].notna()]
    keep = ho["pred"] > 0
    unf, fil = stats(ho), stats(ho[keep])
    rng = np.random.default_rng(1)
    rnd = []
    for _ in range(200):
        mask = pd.Series(False, index=ho.index)
        for y, gy in ho.groupby("y"):
            mask.loc[gy.index] = rng.random(len(gy)) < float((gy["pred"] > 0).mean())
        rnd.append(stats(ho[mask])["avg_month"])
    by_year = {int(y): dict(n=int(len(g)), kept=round(float((g["pred"] > 0).mean()), 3), all=round(float(g["ret"].mean()), 3),
                            kept_ret=round(float(g.loc[g["pred"] > 0, "ret"].mean()), 3) if (g["pred"] > 0).any() else None,
                            skipped_ret=round(float(g.loc[g["pred"] <= 0, "ret"].mean()), 3) if (g["pred"] <= 0).any() else None)
               for y, g in df[df["pred"].notna()].groupby("y")}
    res = dict(unfiltered=unf, learned=fil, kept_share=round(float(keep.mean()), 3) if len(ho) else None,
               random_filter_percentile=round(float((np.array(rnd) < fil["avg_month"]).mean()), 3), by_year=by_year)
    emit(label, res)
    return res


def main():
    now = datetime.now(timezone.utc)
    D = ml_tase.fetch(YahooProvider(HttpClient()), now.date(), days=7300)
    rows = ml_tase.samples(D)
    df = pd.DataFrame([dict(day=r["day"], symbol=r["symbol"], ret=r["ret"], **r["x"]) for r in rows])
    df["y"] = df["day"].str[:4].astype(int)
    emit("data", dict(n=int(len(df)), first=df["day"].min(), last=df["day"].max(), stocks=int(df["symbol"].nunique()),
                      years={int(y): int(n) for y, n in df["y"].value_counts().sort_index().items()},
                      ret_per_trade_all=round(float(df["ret"].mean()), 3)))
    real = report(walk(df), "ta_real")
    plac = report(walk(df, shuffle=True), "ta_placebo_shuffled")
    gain = real["learned"]["avg_month"] - real["unfiltered"]["avg_month"]
    pgain = plac["learned"]["avg_month"] - plac["unfiltered"]["avg_month"]
    emit("verdict", dict(real_gain_per_month=round(gain, 4), placebo_gain_per_month=round(pgain, 4),
                         learns_from_failures=bool(gain > 0 and real["random_filter_percentile"] >= 0.95 and pgain <= gain / 2),
                         reaches_6pct=bool(real["learned"]["avg_month"] >= 0.06 and real["learned"].get("worst_month", -1) >= -0.20)))


if __name__ == "__main__":
    main()
