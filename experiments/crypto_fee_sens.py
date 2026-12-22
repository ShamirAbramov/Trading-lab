"""Crypto limit rule (T1, x3% tp4% sl8% h6, strict fills) and the 62.9/37.1 crypto+NY mix under each exchange's
real small-account fees (owner 22.12 "תוסיף את כולם": fees of the exchange the robot would use; he leaves the pick to us).
PRE-REGISTERED 2026-12-22 ~20:50 UTC. Fee per side as a blend: the entry and the target are resting limits (maker),
stops and time exits are market orders (taker); the research treated every side as 0.10%. Exchanges (lowest tier,
read 22.12): OKX 0.08/0.10, Binance 0.10/0.10, Bybit 0.10/0.10, Alpaca 0.15/0.25, Coinbase Advanced 0.00/0.60
(maker/taker per crypto.news 8.9.2026, so maker 0 is an upper-bound case), Kraken Pro 0.40/0.80.
Same months as before: 2023-01..2026-11, average month, worst month, drawdown."""
import os
import re
import subprocess
import sys
import types

ARGV = sys.argv[1:]
sys.argv[1:] = ARGV + ["--pen", "0.003", "--same-bar-stop", "1"]
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EX = dict(OKX=(0.0008, 0.0010), Binance=(0.0010, 0.0010), Bybit=(0.0010, 0.0010), Alpaca=(0.0015, 0.0025),
          Coinbase=(0.0, 0.0060), Kraken=(0.0040, 0.0080))
src = open(os.path.join(HERE, "monthly_paths.py")).read()
# per-trade cost: entry maker + exit maker at the target, taker otherwise
src = src.replace("fee, rng = 0.001, np.random.default_rng(0)", "fee, rng = 0.0, np.random.default_rng(0)")
src = src.replace("trades.append((t[k], r - 2 * fee))",
                  "trades.append((t[k], r - FEE_M - (FEE_M if r == tp else FEE_T)))")
assert "FEE_M" in src


def stats(m):
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3),
                by_year={int(y): round(float(g.mean()), 4) for y, g in m.groupby(m.index.year)})


def daily(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s.groupby(s.index.normalize()).sum()


def main():
    cr = MP.D.fetch(MP.D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    fx = MP.etf_daily(MP.D.fetch(MP.D.arg("--fixed-run"), "/tmp/fx"))
    fx["date"] = pd.to_datetime(fx["date"])
    cap = {}
    MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    MP.t2(fx)
    ny = daily(cap["T2_overnight"]["SOXL"][0])
    res = {}
    for ex, (fm, ft) in EX.items():
        mod = types.ModuleType("mp_fee")
        mod.__dict__.update(FEE_M=fm, FEE_T=ft, __name__="mp_fee", __file__=os.path.join(HERE, "monthly_paths.py"))
        exec(compile(src, "mp_fee", "exec"), mod.__dict__)
        got = {}
        mod.judge = lambda name, cands, k=3: got.__setitem__(name, cands)
        mod.t1(cr)
        c = daily(got["T1_crypto_flush_catcher"]["x0.03_tp0.04_sl0.08_h6"][0])
        idx = c.index.union(ny.index)
        mix = 0.629 * c.reindex(idx, fill_value=0.0) + 0.371 * ny.reindex(idx, fill_value=0.0)
        res[ex] = dict(fees=dict(maker=fm, taker=ft), crypto=stats(MP.months(c[c.index.year >= 2023], "2023-01", "2026-11")),
                       mix=stats(MP.months(mix[mix.index.year >= 2023], "2023-01", "2026-11")))
        MP.emit("fee_" + ex, res[ex])


if __name__ == "__main__":
    main()
