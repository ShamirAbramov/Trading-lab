"""Audit of the combined paper book as it runs from 28.12 (owner 29.12 "אנחנו צריכים להוכיח היום רווחיות"): 30% LOWVOL,
21% BTC trend, 30.8% crypto resting-limit, 18.2% NY overnight (combo_lowvol.py lowvol30). Real data only, the same
frozen series as combo_lowvol.py. Nothing is tuned here; every check is a stress or a chance test of the fixed book:
  A  each year 2017-2026 and test 2023-01..2026-11 (months, worst, drawdown, losing months)
  B  each sleeve alone in the test period, and the book without each sleeve
  C  costs doubled+: extra 0.10% a side on every NY overnight day, every crypto trade day, every BTC switch, and
     0.20% a month on the low-vol sleeve (on top of the costs already in the series)
  D  the book without its 3 best test months
  E  block bootstrap (3-month blocks, 5,000 draws) of test months: 90% range of the average month, share of draws <= 0
Monthly = compounded daily returns; months with no trading count as 0."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_lowvol as CL  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

S, CB = CL.S, CL.CB
W = dict(crypto=0.3082, ny=0.1818, btc=0.21, LOWVOL=0.30)


def book(s, w=W):
    return sum(s[k] * v for k, v in w.items())


def mon(day, a="2023-01", z="2026-11"):
    return CB.monthly(day[(day.index >= f"{a}-01")], a, z)


res = {}
b = book(S)
res["A_years"] = {str(y): CB.st(CB.monthly(b[b.index.year == y], f"{y}-01", f"{y}-12" if y < 2026 else "2026-11"))
                  for y in range(2017, 2027)}
res["A_train_2017_22"] = CB.st(CB.monthly(b[b.index.year <= 2022], "2017-01", "2022-12"))
mt = mon(b)
res["A_test"] = CB.st(mt)
res["B_sleeve_alone_test"] = {k: CB.st(mon(S[k])) for k in W}
res["B_without_test"] = {}
for k in W:
    w = {x: v for x, v in W.items() if x != k}
    sc = 1 / sum(w.values())
    res["B_without_test"][k] = CB.st(mon(book(S, {x: v * sc for x, v in w.items()})))
x = 0.001
stress = S.copy()
stress["ny"] = S.ny - (S.ny != 0) * 2 * x
stress["crypto"] = S.crypto - (S.crypto != 0) * 2 * x
sw = (S.btc != 0).astype(int).diff().abs().fillna(0)
stress["btc"] = S.btc - sw * x
first = S.index.to_series().groupby(S.index.to_period("M")).transform("min") == S.index.to_series()
stress["LOWVOL"] = S.LOWVOL - first.astype(float) * 0.002
res["C_costs_up_test"] = CB.st(mon(book(stress)))
res["C_costs_up_train"] = CB.st(CB.monthly(book(stress)[book(stress).index.year <= 2022], "2017-01", "2022-12"))
res["D_without_best3_test"] = CB.st(mt.drop(mt.nlargest(3).index))
rng = np.random.default_rng(0)
v = mt.values
n, blk = len(v), 3
draws = []
for _ in range(5000):
    starts = rng.integers(0, n - blk + 1, size=n // blk + 1)
    s = np.concatenate([v[i:i + blk] for i in starts])[:n]
    draws.append(s.mean())
draws = np.array(draws)
res["E_bootstrap_test"] = dict(avg_p5=round(100 * float(np.percentile(draws, 5)), 2),
                               avg_p50=round(100 * float(np.percentile(draws, 50)), 2),
                               avg_p95=round(100 * float(np.percentile(draws, 95)), 2),
                               share_le_0=round(float((draws <= 0).mean()), 4))
res["test_months"] = {str(k): round(100 * float(val), 2) for k, val in mt.items()}
for k, val in res.items():
    print("AU_JSON", json.dumps({k: val}), flush=True)
json.dump(res, open("experiments/out/combo_audit.json", "w"), indent=1)
