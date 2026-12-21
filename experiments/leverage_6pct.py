"""How much size would 6-7% a month take? (owner 21.12: "אנחנו יכולים להעלות את התשואה שלנו ל6-7?")

PRE-REGISTERED 2026-12-21 ~18:45 UTC. Research only, nothing goes live.
Inputs: the per-trade dumps of the two closest methods (daytrade_search.py --dump): crypto C6 (5% flush on 10x
volume) and small-cap F1 (15-minute range on 20%+ gappers, 0.25%/side), each with the pre-registered 60-day switch
(trade a rule only while its trades of the previous 60 days, >= 10, averaged > 0).
Base size: a third of the account per trade, at most 3 trades a day (what the robot does). Size multiplier L scales
every trade (L = 1 is the base; L = 3 puts the whole account in each trade; above 3 means borrowing).
On the unseen years 2023-2026, per method and for both together: average monthly return, worst month, max drawdown
of the month-end account, at L = 1, 2, 3, 5 and at the L that would average 6.5% a month. Chance of losing half the
account within 12 months: 10,000 draws of 12 months from the actual monthly returns (with replacement).
A day whose loss would exceed the whole account is capped at -100% (ruin).
Usage: leverage_6pct.py --trade-runs CRYPTO_RUN,SMALL_RUN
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


def switch(rows):
    r = rows.sort_values("t").reset_index(drop=True)
    daily = r.groupby("t")["net"].agg(["sum", "count"])
    keep = {}
    for t in daily.index:
        w = daily[(daily.index < t) & (daily.index >= t - pd.Timedelta(days=60))]
        n = w["count"].sum()
        keep[t] = bool(n >= 10 and w["sum"].sum() / n > 0)
    return r[r["t"].map(keep)]


def monthly(trades, L):
    """Daily account return = sum of (net x L/3) over the day's trades (at most 3), compounded by month."""
    t = trades.sample(frac=1.0, random_state=0).groupby("t").head(3)
    day = (t.groupby("t")["net"].sum() * L / 3.0).clip(lower=-1.0)
    eq = (1 + day).cumprod()
    m = (1 + day).groupby(day.index.to_period("M")).prod() - 1
    full = pd.period_range("2023-01", "2026-12", freq="M")
    m = m.reindex(full, fill_value=0.0)
    meq = (1 + m).cumprod()
    return m, float((meq / meq.cummax() - 1).min()), float((eq / eq.cummax() - 1).min())


def half_risk(m, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.choice(m.values, size=(n, 12))
    path = np.cumprod(1 + x, axis=1)
    return float((path.min(axis=1) <= 0.5).mean())


def deposits(m, n=10000, seed=2):
    """owner 21.12: ₪20,000 start + ₪2,000 every month, all profit reinvested. Account after 12 and 24 months from
    random draws of the real monthly returns (median and the bad 10%). Deposits are not profit: the return shown
    elsewhere is the monthly (time-weighted) return."""
    rng = np.random.default_rng(seed)
    x = rng.choice(m.values, size=(n, 24))
    acc = np.full(n, 20000.0)
    out = {}
    for k in range(24):
        acc = acc * (1 + x[:, k]) + 2000.0
        if k + 1 in (12, 24):
            out[f"m{k + 1}"] = dict(median=round(float(np.median(acc)), -2), bad10=round(float(np.quantile(acc, .1)), -2),
                                    deposited=20000 + 2000 * (k + 1))
    return out


def report(name, tr):
    ho = tr[tr["t"].dt.year >= 2023]
    out = dict(trades=int(len(ho)))
    for L in (1, 2, 3, 5):
        m, dd_m, dd_d = monthly(ho, L)
        out[f"L{L}"] = dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                            best_month=round(float(m.max()), 4), losing_months=int((m < 0).sum()), months=len(m),
                            max_dd=round(dd_d, 3), half_in_12m=round(half_risk(m), 3), with_deposits=deposits(m))
    lo, hi = 0.1, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        m, _, _ = monthly(ho, mid)
        lo, hi = (mid, hi) if m.mean() < 0.065 else (lo, mid)
    m, dd_m, dd_d = monthly(ho, hi)
    out["for_6_5pct"] = dict(L=round(hi, 2), avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                             losing_months=int((m < 0).sum()), max_dd=round(dd_d, 3), half_in_12m=round(half_risk(m), 3),
                             with_deposits=deposits(m),
                             reached=bool(m.mean() >= 0.06))
    print("LV_JSON " + json.dumps({name: out}), flush=True)
    return out


def main():
    rows = []
    for r in D.arg("--trade-runs").split(","):
        d = D.fetch(r, f"/tmp/tr{r}", name="experiment-output")
        rows += [pd.read_parquet(os.path.join(d, f)) for f in os.listdir(d) if f.startswith("trades_")]
    tr = pd.concat(rows, ignore_index=True)
    tr["t"] = pd.to_datetime(tr["t"]).dt.tz_localize(None).dt.normalize()
    c6 = switch(tr[(tr["phase"] == "crypto") & (tr["family"] == "C6")])
    f1 = switch(tr[(tr["phase"] == "small") & (tr["family"] == "F1")])
    res = dict(crypto_C6=report("crypto_C6", c6), small_F1=report("small_F1", f1),
               both=report("both", pd.concat([c6, f1])))
    os.makedirs("out", exist_ok=True)
    json.dump(res, open("out/leverage_6pct.json", "w"), indent=1)


if __name__ == "__main__":
    main()
