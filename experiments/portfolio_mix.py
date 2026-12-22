"""Crypto + Tel Aviv + New York together (owner 22.12: "אנחנו רוצים שילוב של קריפטו תל אביב וניו יורק").

PRE-REGISTERED 2026-12-22 ~16:15 UTC, before any result. The closest candidate of each market, each already defined
and tested on its own (no new choices here):
  crypto  T1 resting-limit catcher, strict fills, variant chosen on train (experiments/monthly_paths.py)
  TA      the robot's gap rule with its New York-price exit and own-record skip (experiments/ta_exits_20y.py)
  NY      T2 overnight hold, the ETF chosen on train (experiments/monthly_paths.py)
Daily returns of each; the mix splits the account: (a) equal thirds, (b) weights by inverse volatility measured on
2017-2022 only. Judged on 2023-01..2026-11 by month: average, worst month, drawdown, correlations between the three, and
the ₪20,000 account with ₪2,000 deposited a month after 12 and 24 months. Question: does the mix beat each one alone
(average month per unit of worst month), and does it reach 6-7%?
Usage: portfolio_mix.py --crypto-run RUN --fixed-run RUN"""
import json
import os
import subprocess
import sys

ARGV = sys.argv[1:]
sys.argv[1:] = ARGV + ["--pen", "0.003", "--same-bar-stop", "1"]
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = MP.D


def best(cands):
    tr = {v: float(MP.months(s[s.index.year <= 2022], "2017-01", "2022-12").mean()) for v, (s, b) in cands.items()}
    k = max(tr, key=tr.get)
    s = cands[k][0].copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return k, s.groupby(s.index.normalize()).sum()


def ta_daily():
    from datetime import datetime, timezone
    from tradinglab import ml_tase
    from tradinglab.tase import COST, MAX_GAP, MIN_TURNOVER_ILS, PAIRS, THRESHOLD
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    Dd = ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date(), days=7300)
    FX, rows = Dd.get("ILS=X") or [], []
    for us, ta in PAIRS.items():
        U, T, rec = Dd.get(us) or [], Dd.get(ta) or [], []
        for i in range(40, len(T)):
            b = T[i]
            d = b.time.date()
            if not b.open or not b.close or ml_tase.bad_bar(b, T[i - 1]):
                continue
            f = ml_tase.feature_row(U, T[:i], FX, d, b.open, 0.5, 0.5)
            if not f or f["turnover"] < MIN_TURNOVER_ILS or not (THRESHOLD <= abs(f["diff"]) < MAX_GAP):
                continue
            s = 1 if f["long"] else -1
            a = s * 100 * (b.close / b.open - 1) - COST
            hit = b.high >= f["implied_raw"] if s > 0 else b.low <= f["implied_raw"]
            bx = (s * 100 * (f["implied_raw"] / b.open - 1) - COST) if hit else a
            if not (len(rec) >= 5 and np.mean(rec[-20:]) < 0):
                rows.append((pd.Timestamp(d), bx / 100))
            rec.append(bx)
    s = pd.DataFrame(rows, columns=["d", "r"]).groupby("d")["r"].mean()
    return s


def stats(day, a="2023-01", b="2026-11"):
    m = (1 + day).groupby(day.index.to_period("M")).prod() - 1
    m = m.reindex(pd.period_range(a, b, freq="M"), fill_value=0.0)
    eq = (1 + m).cumprod()
    return m, dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                   max_dd=round(float((eq / eq.cummax() - 1).min()), 3), losing_months=int((m < 0).sum()),
                   with_deposits=MP.deposits(m))


def main():
    cap = {}
    judge = MP.judge
    MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    MP.t1(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))
    fx = MP.etf_daily(D.fetch(D.arg("--fixed-run"), "/tmp/fx"))
    fx["date"] = pd.to_datetime(fx["date"])
    MP.t2(fx)
    MP.judge = judge
    kc, crypto = best(cap["T1_crypto_flush_catcher"])
    kn, ny = best(cap["T2_overnight"])
    ta = ta_daily()
    S = pd.concat(dict(crypto=crypto, ta=ta, ny=ny), axis=1).fillna(0.0).sort_index()
    S = S[S.index >= "2017-01-01"]
    tr = S[S.index.year <= 2022]
    vol = tr.std()
    w_iv = (1 / vol) / (1 / vol).sum()
    mixes = dict(crypto=dict(crypto=1.0), ta=dict(ta=1.0), ny=dict(ny=1.0),
                 equal_thirds=dict(crypto=1 / 3, ta=1 / 3, ny=1 / 3), inverse_vol=w_iv.round(3).to_dict(),
                 ny_crypto_half=dict(crypto=0.5, ny=0.5),         # owner 22.12 "ניו יורק וקריפטו לבד?"
                 ny_crypto_inverse_vol=((1 / vol[["crypto", "ny"]]) / (1 / vol[["crypto", "ny"]]).sum()).round(3).to_dict())
    res = dict(chosen=dict(crypto=kc, ny=kn, ta="gap rule, New York-price exit, own-record skip"))
    months = {}
    for name, w in mixes.items():
        day = sum(S[k] * v for k, v in w.items())
        m, st = stats(day)
        months[name] = m
        res[name] = dict(weights={k: round(float(v), 3) for k, v in w.items()}, **st)
    mm = pd.DataFrame({k: months[k] for k in ("crypto", "ta", "ny")})
    res["monthly_correlation_2023_2026"] = mm.corr().round(2).to_dict()
    MP.emit("portfolio_mix", res)


if __name__ == "__main__":
    main()
