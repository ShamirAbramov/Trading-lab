"""Walk-forward of the combined paper book (owner 29.12 "מה עוד חסר לנו כדי להוכיח רווחיות"). Real frozen data only, the same
series as combo_lowvol.py. PRE-REGISTERED 29.12 12:15Z, before running:
  For each year Y = 2019..2026, using ONLY data before 1 Jan Y:
    crypto   the resting-limit variant (24 in monthly_paths.t1) with the best average month before Y
    NY       the overnight ETF (8 in monthly_paths.t2) with the best average month before Y
    BTC      fixed rule (prior close above its 100-day average), LOWVOL fixed rule (both chosen before 2023, not refit)
    weights  W1 the live weights (30.8/18.2/21/30), and W2 inverse volatility of monthly returns before Y
  then Y is scored once. Concatenated out-of-sample years 2019-2026 are the result.
  Costs: as modelled ("base"); "double": every cost paid again (crypto +0.10% a side on up to 3 trades a day -> +0.20%
  of the sleeve on each trade day, NY +0.10% per night, BTC +0.25% per switch, LOWVOL +0.20% a month).
  Chance: the same walk-forward with each crypto variant's random-time twins (same bars, a random earlier day) in place
  of its real signals.
Months with no trading count as 0."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combo_lowvol as CL  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CB = CL.CB
cap = CB.cap
L = CL.L


def norm(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s.groupby(s.index.normalize()).sum()


crypto = {k: norm(v[0]) for k, v in cap["T1_crypto_flush_catcher"].items()}
twins = {k: norm(v[1]) for k, v in cap["T1_crypto_flush_catcher"].items()}
ny = {k: norm(v[0]) for k, v in cap["T2_overnight"].items()}
btc = CB.S.btc
lv = L["LOWVOL"]
idx = CB.S.index


def mavg(s, end):
    s = s[(s.index < end) & (s.index >= "2017-01-01")]
    if not len(s):
        return -9.0
    return float(((1 + s).groupby(s.index.to_period("M")).prod() - 1).mean())


def mstd(s, end):
    s = s[(s.index < end) & (s.index >= "2017-01-01")]
    m = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    return float(m.std()) if len(m) > 3 else 1.0


W1 = dict(crypto=0.3082, ny=0.1818, btc=0.21, lv=0.30)


def run(cost="base", use_twins=False):
    days, picks = [], {}
    for y in range(2019, 2027):
        end = pd.Timestamp(f"{y}-01-01")
        kc = max(crypto, key=lambda k: mavg(crypto[k], end))
        kn = max(ny, key=lambda k: mavg(ny[k], end))
        c = (twins if use_twins else crypto)[kc].reindex(idx).fillna(0.0)
        n = ny[kn].reindex(idx).fillna(0.0)
        b = btc.reindex(idx).fillna(0.0)
        l = lv.reindex(idx).fillna(0.0)
        if cost == "double":
            c = c - (c != 0) * 0.002
            n = n - (n != 0) * 0.001
            sw = (b != 0).astype(int).diff().abs().fillna(0)
            b = b - sw * 0.0025
            first = idx.to_series().groupby(idx.to_period("M")).transform("min") == idx.to_series()
            l = l - first.astype(float).values * 0.002
        parts = dict(crypto=c, ny=n, btc=b, lv=l)
        inv = {k: 1 / max(mstd(v, end), 1e-4) for k, v in parts.items()}
        W2 = {k: v / sum(inv.values()) for k, v in inv.items()}
        sel = (idx >= end) & (idx < pd.Timestamp(f"{y + 1}-01-01"))
        for name, w in (("W1", W1), ("W2", W2)):
            d = sum(parts[k] * w[k] for k in parts)
            days.append((name, d[sel]))
        picks[y] = dict(crypto=kc, ny=kn, W2={k: round(v, 3) for k, v in W2.items()})
    out = {}
    for name in ("W1", "W2"):
        s = pd.concat([d for nm, d in days if nm == name]).sort_index()
        m = CB.monthly(s, "2019-01", "2026-11")
        out[name] = dict(all=CB.st(m),
                         by_year={str(y): CB.st(m[m.index.year == y]) for y in range(2019, 2027)},
                         y2023_26=CB.st(m[m.index.year >= 2023]))
    return out, picks


res = {}
for lab, kw in (("base", {}), ("double_cost", dict(cost="double")), ("chance_twins", dict(use_twins=True))):
    r, picks = run(**kw)
    res[lab] = r
    if lab == "base":
        res["picks"] = picks
for k, v in res.items():
    print("WF_JSON", json.dumps({k: v}), flush=True)
os.makedirs("experiments/out", exist_ok=True)
json.dump(res, open("experiments/out/combo_walkforward.json", "w"), indent=1)
