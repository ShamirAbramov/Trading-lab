"""Round 4 (owner 27.12 "אנחנו רוצים כמה שפחות הפסדים", "תמשיך במשימה"): book-level loss guards on the combined book
as it runs from 28.12 (30% LOWVOL, 21% BTC trend, 30.8% crypto limit, 18.2% NY overnight; combo_lowvol.py lowvol30).
PRE-REGISTERED, thresholds fixed before running, decided at month end with that month's result only:
  R1  after a month below -5%, the next month runs at half size (the rest cash)
  R2  while month-end equity is more than 10% below its highest month-end, the next month runs at half size
  R3  R1 and R2 together (half size if either fires)
Train 2017-2022, test 2023-01..2026-11; same metrics as combo_btc_trend.py."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_lowvol as CL  # noqa: E402  (re-runs rounds 2 and 3, exposes S, CB)
import pandas as pd  # noqa: E402

S, CB = CL.S, CL.CB
base = (S.crypto * 0.7 * 0.629 + S.ny * 0.7 * 0.371 + S.btc * 0.3) * 0.7 + S.LOWVOL * 0.3


def guard(m, rule):
    out, eq, peak, prev = [], 1.0, 1.0, 0.0
    for r in m:
        half = (rule in ("R1", "R3") and prev < -0.05) or (rule in ("R2", "R3") and eq < 0.9 * peak)
        x = r * (0.5 if half else 1.0)
        out.append(x)
        eq *= 1 + x
        peak = max(peak, eq)
        prev = x
    return pd.Series(out, index=m.index)


res = {}
for lab, a, z, sel in (("train", "2017-01", "2022-12", base[base.index.year <= 2022]),
                       ("test", "2023-01", "2026-11", base[base.index >= "2023-01-01"])):
    m = CB.monthly(sel, a, z)
    for rule in ("none", "R1", "R2", "R3"):
        res.setdefault(rule, {})[lab] = CB.st(m if rule == "none" else guard(m, rule))
for k, v in res.items():
    print("GD_JSON", json.dumps({k: v}), flush=True)
json.dump(res, open("experiments/out/combo_guards.json", "w"), indent=1)
