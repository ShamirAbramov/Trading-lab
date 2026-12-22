"""Adapt the crypto + New York mix to the market (owner 21.12 "מתאימים את עצמנו כל פעם בהתאם לשוק", 22.12 target ~4% a
month, "אתה תעשה הכל כדי שזה יקרה").

PRE-REGISTERED 2026-12-22 ~18:15 UTC, before any result. Same candidates as experiments/portfolio_mix.py: the crypto
T1 resting-limit grid (strict fills, --pen 0.003 --same-bar-stop 1) and the T2 overnight ETFs. Instead of one choice made
on 2017-2022, the mix re-chooses using only the past:
  A  yearly:  each January, the crypto variant and the ETF with the best average month over the previous 24 months;
              weights by inverse volatility of those 24 months; a sleeve whose chosen candidate averaged <= 0 sits in cash.
  B  monthly: the same each month, over the previous 12 months.
Judged on 2023-01..2026-11 by month (average, worst month, drawdown), against the fixed mix (62.9/37.1, chosen on
2017-2022), also 2025-01..2026-11 alone. Adapting helps only if A or B beats the fixed mix's average month without a
worst month more than 5 points worse; it reaches the target only if the average is >= 4% with the worst month >= -20%.
Usage: adaptive_mix.py --crypto-run RUN --fixed-run RUN"""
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


def daily(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s.groupby(s.index.normalize()).sum()


def monthly(s):
    return (1 + s).groupby(s.index.to_period("M")).prod() - 1


def stats(m):
    eq = (1 + m).cumprod()
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3), losing_months=int((m < 0).sum()), months=int(len(m)),
                by_year={int(y): round(float(g.mean()), 4) for y, g in m.groupby(m.index.year)}, with_deposits=MP.deposits(m))


def main():
    cap = {}
    judge = MP.judge
    MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    MP.t1(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))
    fx = MP.etf_daily(D.fetch(D.arg("--fixed-run"), "/tmp/fx"))
    fx["date"] = pd.to_datetime(fx["date"])
    MP.t2(fx)
    MP.judge = judge
    per = pd.period_range("2017-01", "2026-11", freq="M")
    C = pd.DataFrame({k: monthly(daily(v[0])) for k, v in cap["T1_crypto_flush_catcher"].items()}).reindex(per).fillna(0.0)
    N = pd.DataFrame({k: monthly(daily(v[0])) for k, v in cap["T2_overnight"].items()}).reindex(per)
    N = N.fillna(0.0)
    fixed_c = C.loc[:"2022-12"].mean().idxmax()
    fixed_n = N.loc[:"2022-12"].mean().idxmax()
    fixed = 0.629 * C[fixed_c] + 0.371 * N[fixed_n]

    def run(look, step):
        out, picks = [], {}
        for p in per[per >= pd.Period("2019-01", "M")]:
            if step == "year" and p.month != 1 and picks:
                c, n, wc, wn = picks[max(picks)]
            else:
                past = slice(p - look, p - 1)
                cp, npast = C.loc[past], N.loc[past]
                c, n = cp.mean().idxmax(), npast.mean().idxmax()
                sc, sn = cp[c], npast[n]
                vc, vn = (1 / max(sc.std(), 1e-6)) if sc.mean() > 0 else 0.0, (1 / max(sn.std(), 1e-6)) if sn.mean() > 0 else 0.0
                tot = vc + vn
                wc, wn = (vc / tot, vn / tot) if tot else (0.0, 0.0)
                picks[str(p)] = (c, n, round(wc, 3), round(wn, 3))
            out.append((p, wc * C.at[p, c] + wn * N.at[p, n]))
        return pd.Series(dict(out)), picks

    A, pa = run(24, "year")
    B, pb = run(12, "month")
    res = dict(fixed_choice=dict(crypto=fixed_c, ny=fixed_n),
               picks_A_yearly={k: v for k, v in pa.items() if k.endswith("-01")},
               picks_B_monthly_2025_26={k: v for k, v in pb.items() if k >= "2025-01"})
    for lab, s in (("fixed", fixed), ("A_yearly_24m", A), ("B_monthly_12m", B)):
        res[lab] = dict(hold_2023_2026=stats(s.loc["2023-01":"2026-11"]), recent_2025_2026=stats(s.loc["2025-01":"2026-11"]))
    f = res["fixed"]["hold_2023_2026"]
    for lab in ("A_yearly_24m", "B_monthly_12m"):
        h = res[lab]["hold_2023_2026"]
        res[lab]["helps"] = bool(h["avg_month"] > f["avg_month"] and h["worst_month"] >= f["worst_month"] - 0.05)
        res[lab]["reaches_4pct"] = bool(h["avg_month"] >= 0.04 and h["worst_month"] >= -0.20)
    MP.emit("adaptive_mix", res)


if __name__ == "__main__":
    main()
