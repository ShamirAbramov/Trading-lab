"""Adaptive layer: read the market, pick the method that fits, or sit out (owner 21.12: "אנחנו לא מתמקדים בשיטה
ספציפית אלא מתאימים את עצמנו כל פעם בהתאם לשוק וכל פעם משתמשים בשיטה המתאימה").

PRE-REGISTERED 2026-12-21 ~05:45 UTC, before any result of this layer was seen.
Inputs: the per-trade records of every family's TRAIN-chosen variant (daytrade_search.py --dump) from the phases
crypto (5-min, 50 coins), small caps (gap >= 20%), gappers (gap >= 4%) and fixed (1-min ETFs and big stocks).
Market state on each day, from data up to the PREVIOUS day's close only, separately for stocks (SPY) and crypto
(BTC, Bitstamp): trend = close above its 200-day average; volatility = 20-day stdev of daily returns above or
below its median over the training years -> 4 states (up/calm, up/wild, down/calm, down/wild).
Walk-forward by calendar year Y = 2020..2026: using only trades before 1 January Y,
  A "allowed": a method is used in a state if its trades in that state number >= 30 and average > 0 net;
  B "best one": in each state only the method with the highest such average (> 0, >= 30 trades), else sit out.
Each day at most 3 trades (a third of ₪20,000 each); if more qualify, 3 are taken at random (seed 0).
Every taken trade carries its random twin from the search (same day / same bar of an earlier day, same stop,
target, hold and costs): the layer is credited only for beating those twins.
Baselines: "always on" (every method, every day, same 3-a-day cap) and the same layer applied to the twins.
Honest window: 2023-2026 only (the methods' variants were chosen on 2016-2022, so 2020-2022 is not unseen).
PASS: in 2023-2026, mean net per trade > 0, daily P&L bootstrap p < 0.05 (3-week blocks) AND beats its twins
(weekly diff bootstrap p < 0.05), Bonferroni x2 (A and B). Reported per year and as ₪/day.
Usage: adaptive_switch.py --trade-runs R1,R2,.. --daily-run RUN --crypto-run RUN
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

PER, CAP = 20000.0 / 3, 3
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/adaptive_switch.json", "w"), indent=1, default=str)
    print("AS_JSON " + json.dumps({k: v}, default=str), flush=True)


def states(close, train_end=2022):
    c = close.sort_index()
    r = c.pct_change()
    vol = r.rolling(20).std()
    med = vol[vol.index.year <= train_end].median()
    up = c > c.rolling(200).mean()
    st = np.where(up, "up", "down").astype(object) + "/" + np.where(vol > med, "wild", "calm").astype(object)
    st = pd.Series(st, index=c.index).where(vol.notna() & c.rolling(200).mean().notna())
    return st.shift(1)                                              # known at the start of the day


def load():
    trades = []
    for r in D.arg("--trade-runs").split(","):
        d = D.fetch(r, f"/tmp/tr{r}", name="experiment-output")
        trades += [pd.read_parquet(os.path.join(d, f)) for f in os.listdir(d) if f.startswith("trades_")]
    tr = pd.concat(trades, ignore_index=True)
    tr["t"] = pd.to_datetime(tr["t"]).dt.tz_localize(None).dt.normalize()
    tr["method"] = tr["phase"] + ":" + tr["family"]
    tr["asset"] = np.where(tr["phase"] == "crypto", "crypto", "stocks")
    dd = D.fetch(D.arg("--daily-run"), "/tmp/dly")
    daily = pd.read_parquet(os.path.join(dd, "daily_ohlc.parquet"))
    spy = daily[daily["symbol"] == "SPY"].set_index("date")["close"]
    spy.index = pd.to_datetime(spy.index).tz_localize(None) if getattr(spy.index, "tz", None) else pd.to_datetime(spy.index)
    cr = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    b = pd.read_parquet(os.path.join(cr, "btc_bitstamp_1h.parquet"))
    btc = b.set_index(b["t"].dt.floor("D").dt.tz_localize(None))["close"].groupby(level=0).last()
    s_st, c_st = states(spy), states(btc)
    tr["state"] = np.where(tr["asset"] == "crypto", tr["t"].map(c_st), tr["t"].map(s_st.reindex(
        pd.date_range(s_st.index.min(), s_st.index.max())).ffill()))
    return tr.dropna(subset=["state"])


def cap(df, seed=0):
    """At most CAP trades a day, the kept ones drawn at random."""
    if df.empty:
        return df
    return df.sample(frac=1.0, random_state=seed).groupby("t").head(CAP).sort_values("t")


def p_daily(x):
    return D.boot(np.asarray(x, float))


def evaluate(sel, days, name):
    if sel.empty:
        return dict(trades=0)
    ho = sel[sel["t"].dt.year >= 2023]
    hdays = [d for d in days if d.year >= 2023]
    pnl = ho.groupby("t")["net"].sum().reindex(hdays, fill_value=0.0) * PER
    diff = (ho["net"] - ho["tw"]).groupby(ho["t"].dt.to_period("W")).mean()
    p1, p2 = p_daily(pnl.groupby(pnl.index.to_period("W")).sum().values), D.boot(diff.values)
    out = dict(trades_2023_26=int(len(ho)), days_traded=int((pnl != 0).sum()), days=len(hdays),
               net_per_trade=round(float(ho["net"].mean()), 5) if len(ho) else None,
               vs_twin=round(float((ho["net"] - ho["tw"]).mean()), 5) if len(ho) else None,
               ils_per_day=round(float(pnl.mean()), 1), ils_total=round(float(pnl.sum()), 0),
               days_at_or_over_200=int((pnl >= 200).sum()), worst_day=round(float(pnl.min()), 0),
               p_profit=None if p1 is None else round(min(1.0, p1 * 2), 4),
               p_vs_twin=None if p2 is None else round(min(1.0, p2 * 2), 4),
               by_year={int(y): [int(len(g)), round(float(g["net"].mean()), 5), round(float(g["net"].sum() * PER), 0)]
                        for y, g in sel.groupby(sel["t"].dt.year)})
    out["passed"] = bool(out["net_per_trade"] and out["net_per_trade"] > 0 and out["p_profit"] is not None
                         and out["p_profit"] < 0.05 and out["p_vs_twin"] is not None and out["p_vs_twin"] < 0.05)
    return out


def main():
    tr = load()
    days = sorted(tr["t"].unique())
    days = [pd.Timestamp(d) for d in days]
    emit("data", dict(trades=int(len(tr)), methods=sorted(tr["method"].unique()),
                      first=str(min(days).date()), last=str(max(days).date())))
    selA, selB, rules = [], [], {}
    for y in range(2020, 2027):
        past = tr[tr["t"].dt.year < y]
        stats = past.groupby(["method", "state"])["net"].agg(["count", "mean"]).reset_index()
        ok = stats[(stats["count"] >= 30) & (stats["mean"] > 0)]
        allowed = set(zip(ok["method"], ok["state"]))
        best = ok.sort_values("mean", ascending=False).drop_duplicates("state")
        bestset = set(zip(best["method"], best["state"]))
        cur = tr[tr["t"].dt.year == y]
        key = list(zip(cur["method"], cur["state"]))
        selA.append(cur[[k in allowed for k in key]])
        selB.append(cur[[k in bestset for k in key]])
        rules[y] = dict(allowed=sorted(f"{m}@{s}" for m, s in allowed), best=sorted(f"{m}@{s}" for m, s in bestset))
    emit("rules_by_year", rules)
    A, B = cap(pd.concat(selA)), cap(pd.concat(selB))
    always = cap(tr[tr["t"].dt.year >= 2020])
    emit("A_allowed", evaluate(A, days, "A"))
    emit("B_best_one", evaluate(B, days, "B"))
    emit("always_on", evaluate(always, days, "always"))
    ho = tr[tr["t"].dt.year >= 2023]
    emit("state_table_2023_26", ho.groupby(["method", "state"])["net"].agg(["count", "mean"]).round(5)
         .reset_index().to_dict(orient="records"))


if __name__ == "__main__":
    main()
