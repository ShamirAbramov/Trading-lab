"""Full training + day-by-day review (owner 21.12: "תבצע אימון מקיף על הכל ותבדוק באילו ימים המערכת זיהתה והתריעה
בזמן ויצאנו ברווח, באיזה ימים לא, תלמד ותנתח"; "לא נסחר כל יום, מנצל הזדמנויות").

PRE-REGISTERED 2026-12-21 ~01:30 UTC, before any result.
Question: at 10:00 New York time, can a model trained on 2016-2022 pick the stocks that will keep rising until the
close, well enough to pay costs, if it trades ONLY on days when its confidence is high (otherwise stays out)?
Pool each day: the gap-ups >= 4% and the random liquid names of the 5-minute dataset (intraday_fetch.py --part min5).
Features at the 10:00 close, from bars <= 10:00 and the prior close only: gap; return 9:30-10:00; return from the
prior close; volume of the first 30 minutes / normal; close vs VWAP; 30-minute range / open; where the close sits in
that range; log price; log normal dollar volume; group (gap or random); hour-0 trend (bars up of 6).
Label: return from the 10:00 close to the last close (15:55 bar) minus 0.20% costs.
Model: sklearn HistGradientBoostingRegressor (defaults, random_state 0), trained ONCE on 2016-2022; nothing is
tuned on 2023-2026. Trade rule: on each day, the up to 3 names whose prediction is above T (T = the 95th
percentile of the TRAIN predictions); no trade on days with none. ₪6,667 a name (a third of ₪20,000).
Random baseline: on the same days, the same number of names drawn at random from the same day's pool.
Test (hold-out 2023-2026 only): weekly mean of (model - random) per trade, 3-week block bootstrap, one-sided p.
PASS: p < 0.05, the difference > 0 and the model's own net per trade > 0.
Day-by-day review on the hold-out, each day one of: "alert + profit", "alert + loss", "no alert, a big riser was
missed" (a pool name rose >= 5% from 10:00 to the close), "no alert, nothing big". Reported with counts, money,
and what separates the good alert days from the bad ones (feature means), for the next round of changes.
Writes out/daybyday_review.json, prints DR_JSON lines.
Usage: daybyday_review.py --daily-run RUN --min5-runs R1,R2
"""
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy", "scikit-learn"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daytrade_search as D  # noqa: E402

COSTS, PER = 0.002, 20000.0 / 3
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/daybyday_review.json", "w"), indent=1, default=str)
    print("DR_JSON " + json.dumps({k: v}, default=str), flush=True)


FEATS = ["gap", "r30", "rpc", "relvol", "vwapdev", "rng", "pos", "lpx", "ldv", "isgap", "ups"]


def features():
    dd = D.fetch(D.arg("--daily-run"), "/tmp/dly")
    daily = pd.read_parquet(os.path.join(dd, "daily_ohlc.parquet")).sort_values(["symbol", "date"])
    daily["prev_close"] = daily.groupby("symbol")["close"].shift(1)
    daily["avgvol"] = daily.groupby("symbol")["volume"].transform(lambda v: v.rolling(20, min_periods=15).mean().shift(1))
    info = daily.set_index(["date", "symbol"])[["open", "prev_close", "avgvol"]]
    del daily
    frames, picks = [], []
    for r in D.arg("--min5-runs").split(","):
        d = D.fetch(r, f"/tmp/m{r}")
        for f in os.listdir(d):
            if f.startswith("min5_pick_"):
                picks.append(pd.read_parquet(os.path.join(d, f)))
            elif f.startswith("min5_") and f.endswith(".parquet"):
                frames.append(pd.read_parquet(os.path.join(d, f)))
    m5 = pd.concat(frames, ignore_index=True)
    m5 = m5.merge(pd.concat(picks)[["date", "symbol", "group"]], on=["date", "symbol"]).sort_values(["date", "symbol", "m"])
    rows = []
    for (t, sym), g in m5.groupby(["date", "symbol"], sort=False):
        if (t, sym) not in info.index or g["m"].iloc[0] != 0 or len(g) < 60:
            continue
        o_d, pc, av = info.loc[(t, sym)]
        o, h, l, c, v = (g[x].values.astype(float) for x in ("open", "high", "low", "close", "volume"))
        if not (pc > 0) or not (av > 0) or abs(o[0] / o_d - 1) > 0.03:
            continue
        tp = (h[:6] + l[:6] + c[:6]) / 3
        vw = (tp * np.maximum(v[:6], 1)).sum() / np.maximum(v[:6], 1).sum()
        hi, lo = h[:6].max(), l[:6].min()
        e = c[5]
        rows.append(dict(date=pd.Timestamp(t), symbol=sym, gap=o[0] / pc - 1, r30=e / o[0] - 1, rpc=e / pc - 1,
                         relvol=v[:6].sum() / (av / 13.0), vwapdev=e / vw - 1, rng=(hi - lo) / o[0],
                         pos=(e - lo) / (hi - lo) if hi > lo else 0.5, lpx=np.log(e), ldv=np.log(av * pc),
                         isgap=float(g["group"].iloc[0] == "gap"), ups=float((c[:6] > o[:6]).sum()),
                         fwd=c[-1] / e - 1))
    df = pd.DataFrame(rows)
    df["net"] = df["fwd"] - COSTS
    return df


def boot_p(x, n=3000, seed=7):
    x = np.asarray(x, float)
    if len(x) < 20:
        return None
    rng = np.random.default_rng(seed)
    m = np.empty(n)
    for b in range(n):
        s = rng.choice(np.arange(max(1, len(x) - 2)), size=len(x) // 3 + 1)
        m[b] = x[(s[:, None] + np.arange(3)).ravel()[:len(x)] % len(x)].mean()
    return float((m <= 0).mean())


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = features()
    tr, ho = df[df["date"].dt.year <= 2022], df[df["date"].dt.year >= 2023].copy()
    emit("data", dict(train_rows=int(len(tr)), hold_rows=int(len(ho)), train_days=int(tr["date"].nunique()),
                      hold_days=int(ho["date"].nunique())))
    mdl = HistGradientBoostingRegressor(random_state=0).fit(tr[FEATS], tr["net"])
    T = float(np.quantile(mdl.predict(tr[FEATS]), 0.95))
    ho["pred"] = mdl.predict(ho[FEATS])
    rng = np.random.default_rng(0)
    trades, rand, days = [], [], []
    for t, g in ho.groupby("date"):
        pick = g[g["pred"] > T].nlargest(3, "pred")
        big = g[g["fwd"] >= 0.05]
        if len(pick):
            r = g.iloc[rng.choice(len(g), size=len(pick), replace=False)]
            trades += [(t, x) for x in pick["net"]]
            rand += [(t, x) for x in r["net"]]
            pnl = float(pick["net"].sum() * PER)
            kind = "alert + profit" if pnl > 0 else "alert + loss"
            caught = int(pick["symbol"].isin(big["symbol"]).sum())
        else:
            pnl, caught = 0.0, 0
            kind = "no alert, big riser missed" if len(big) else "no alert, nothing big"
        days.append(dict(date=str(t.date()), kind=kind, pnl_ils=round(pnl, 1), picks=list(pick["symbol"]),
                         big_risers=int(len(big)), caught=caught))
    tdf, rdf = pd.DataFrame(trades, columns=["t", "net"]), pd.DataFrame(rand, columns=["t", "net"])
    if len(tdf):
        wk = (tdf.groupby(tdf["t"].dt.to_period("W"))["net"].mean()
              - rdf.groupby(rdf["t"].dt.to_period("W"))["net"].mean()).dropna()
        p = boot_p(wk.values)
        dd = pd.DataFrame(days)
        emit("result", dict(threshold=round(T, 5), trades=int(len(tdf)), trade_days=int((dd["pnl_ils"] != 0).sum()),
                            hold_days=int(len(dd)), net_per_trade=round(float(tdf["net"].mean()), 5),
                            random_net_per_trade=round(float(rdf["net"].mean()), 5),
                            win_rate=round(float((tdf["net"] > 0).mean()), 3), p=p,
                            ils_total=round(float(dd["pnl_ils"].sum()), 0),
                            ils_per_calendar_trading_day=round(float(dd["pnl_ils"].mean()), 1),
                            days_at_or_over_200=int((dd["pnl_ils"] >= 200).sum()),
                            passed=bool(p is not None and p < 0.05 and tdf["net"].mean() > rdf["net"].mean()
                                        and tdf["net"].mean() > 0)))
        emit("day_kinds", dd["kind"].value_counts().to_dict())
        emit("money_by_kind", dd.groupby("kind")["pnl_ils"].agg(["count", "sum", "mean"]).round(1).to_dict())
        alerted = ho[ho["pred"] > T]
        emit("what_separates", dict(win=alerted[alerted["net"] > 0][FEATS].mean().round(4).to_dict(),
                                    loss=alerted[alerted["net"] <= 0][FEATS].mean().round(4).to_dict()))
        emit("by_year", tdf.groupby(tdf["t"].dt.year)["net"].agg(["count", "mean"]).round(5).to_dict())
        dd.to_csv("out/daybyday_days.csv", index=False)
    # what the model learned: permutation importance on the hold-out
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(mdl, ho[FEATS], ho["net"], n_repeats=3, random_state=0)
    emit("importance", dict(zip(FEATS, np.round(pi.importances_mean, 6).tolist())))


if __name__ == "__main__":
    main()
