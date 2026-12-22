"""Rolling walk-forward + Monte Carlo on the crypto + New York mix (owner 22.12 pasted spec "wfo_engine.py /
monte_carlo.py": 6-month in-sample, 1-month out-of-sample, small grid, neighbour smoothing, defensive mode,
WFE >= 0.60, OOS median month 4-6%, 95% Monte Carlo max drawdown < 15%).

PRE-REGISTERED 2026-12-22 ~20:40 UTC, before any result. Adapted to our methods and money:
  grid       crypto T1 resting-limit (experiments/monthly_paths.py, strict fills): distance x 3/5/8%, target 2/4%,
             stop 4/8%, hold 1/6 h = 24 sets (the spec's VWAP/ATR/RVOL grid has no counterpart in this method);
             New York overnight: the 8 ETFs (a list, no neighbours).
  each month from 2023-01 to 2026-11: in the 6 months before it, score = annualised return / max(drawdown, 3%)
             x min(1, trading days with a trade / 60); crypto scores are averaged with their +-1-step grid
             neighbours (plateau, not a peak) and the best plateau is used next month, unchanged. A sleeve whose
             chosen set had profit factor < 1.30 or < 45 trade days in-sample runs at half weight (defensive mode,
             the rest in cash). Weights 62.9% crypto / 37.1% New York (set on 2017-2022). Costs as in the research.
  WFE        annualised OOS return / average annualised in-sample return of the sets chosen.
  Monte Carlo 1,000 reshuffles of the OOS days (with replacement): 5th/50th/95th percentile month and the 95th
             percentile worst drawdown; ₪20,000 + ₪2,000 a month after 12 and 24 months.
  Pass (the spec's three numbers): WFE >= 0.60, OOS median month >= 4%, 95% Monte Carlo drawdown < 15%.
Usage: wfo_mix.py --crypto-run RUN --fixed-run RUN"""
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
W_C, W_N = 0.629, 0.371


def daily(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s.groupby(s.index.normalize()).sum()


def score(r):
    """r: daily returns of one in-sample window (days with no trade absent or 0)."""
    if r.empty:
        return -np.inf, 0.0, 0
    eq = (1 + r).cumprod()
    days = max((r.index.max() - r.index.min()).days, 1)
    ann = float(eq.iloc[-1] ** (365.0 / days) - 1)
    dd = float(-(eq / eq.cummax() - 1).min())
    n = int((r != 0).sum())
    pos, neg = float(r[r > 0].sum()), float(-r[r < 0].sum())
    pf = pos / neg if neg > 0 else (np.inf if pos > 0 else 0.0)
    return ann / max(dd, 0.03) * min(1.0, n / 60), pf, n, ann


def main():
    cap = {}
    judge = MP.judge
    MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    MP.t1(D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output"))
    fx = MP.etf_daily(D.fetch(D.arg("--fixed-run"), "/tmp/fx"))
    fx["date"] = pd.to_datetime(fx["date"])
    MP.t2(fx)
    MP.judge = judge
    C = {k: daily(v[0]) for k, v in cap["T1_crypto_flush_catcher"].items()}
    N = {k: daily(v[0]) for k, v in cap["T2_overnight"].items()}
    axes = dict(x=[0.03, 0.05, 0.08], tp=[0.02, 0.04], sl=[0.04, 0.08], h=[1, 6])

    def key(x, tp, sl, h):
        return f"x{x}_tp{tp}_sl{sl}_h{h}"

    def neighbours(k):
        x, tp, sl, h = (float(k.split("_")[0][1:]), float(k.split("_")[1][2:]), float(k.split("_")[2][2:]),
                        int(k.split("_")[3][1:]))
        cur = dict(x=x, tp=tp, sl=sl, h=h)
        out = [k]
        for ax, vals in axes.items():
            i = vals.index(cur[ax])
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    nb = dict(cur, **{ax: vals[j]})
                    kk = key(nb["x"], nb["tp"], nb["sl"], nb["h"])
                    if kk in C:
                        out.append(kk)
        return out

    months = pd.period_range("2023-01", "2026-11", freq="M")

    def pick(series, m, smooth):
        a = (m - 6).to_timestamp()
        b = m.to_timestamp()
        sc = {}
        for k, s in series.items():
            w = s[(s.index >= a) & (s.index < b)]
            sc[k] = score(w)
        base = {k: v[0] for k, v in sc.items()}
        if smooth:
            sm = {k: float(np.mean([base[n] for n in neighbours(k) if np.isfinite(base[n])] or [-np.inf])) for k in base}
        else:
            sm = base
        best = max(sm, key=sm.get)
        _, pf, n, ann = sc[best]
        return best, (pf < 1.30 or n < 45), ann

    log, oos, ann_is = [], {"crypto": [], "ny": [], "mix": []}, {"crypto": [], "ny": [], "mix": []}
    for m in months:
        c, cdef, cann = pick(C, m, True)
        n, ndef, nann = pick(N, m, False)
        wc, wn = W_C * (0.5 if cdef else 1.0), W_N * (0.5 if ndef else 1.0)
        a, b = m.to_timestamp(), (m + 1).to_timestamp()
        cs = C[c][(C[c].index >= a) & (C[c].index < b)]
        ns = N[n][(N[n].index >= a) & (N[n].index < b)]
        idx = cs.index.union(ns.index)
        mix = wc * cs.reindex(idx, fill_value=0.0) + wn * ns.reindex(idx, fill_value=0.0)
        oos["crypto"].append(cs * (0.5 if cdef else 1.0))
        oos["ny"].append(ns * (0.5 if ndef else 1.0))
        oos["mix"].append(mix)
        ann_is["crypto"].append(cann * (0.5 if cdef else 1.0))
        ann_is["ny"].append(nann * (0.5 if ndef else 1.0))
        ann_is["mix"].append(wc * cann + wn * nann)
        log.append(dict(month=str(m), crypto=c, crypto_defensive=bool(cdef), ny=n, ny_defensive=bool(ndef)))
    rng = np.random.default_rng(7)
    res = dict(picks=log[-12:], defensive_months=dict(crypto=sum(x["crypto_defensive"] for x in log),
                                                     ny=sum(x["ny_defensive"] for x in log), of=len(log)))
    for lab in ("crypto", "ny", "mix"):
        r = pd.concat(oos[lab]).sort_index()
        r = r.groupby(r.index).sum()
        mm = MP.months(r, "2023-01", "2026-11")
        eq = (1 + r).cumprod()
        days = max((r.index.max() - r.index.min()).days, 1)
        ann_oos = float(eq.iloc[-1] ** (365.0 / days) - 1)
        wfe = ann_oos / float(np.mean(ann_is[lab])) if np.mean(ann_is[lab]) > 0 else None
        dds, mpct = [], []
        vals = r.values
        per_month = max(1, int(round(len(vals) / len(mm))))
        for _ in range(1000):
            x = rng.choice(vals, size=len(vals), replace=True)
            e = np.cumprod(1 + x)
            dds.append(float((e / np.maximum.accumulate(e) - 1).min()))
            blocks = x[: (len(x) // per_month) * per_month].reshape(-1, per_month)
            mpct.extend(list(np.prod(1 + blocks, axis=1) - 1))
        mc = dict(month_p5=round(float(np.percentile(mpct, 5)), 4), month_p50=round(float(np.percentile(mpct, 50)), 4),
                  month_p95=round(float(np.percentile(mpct, 95)), 4),
                  max_dd_95=round(float(np.percentile(dds, 5)), 3))
        res[lab] = dict(oos_avg_month=round(float(mm.mean()), 4), oos_median_month=round(float(mm.median()), 4),
                        oos_worst_month=round(float(mm.min()), 4), oos_max_dd=round(float((eq / eq.cummax() - 1).min()), 3),
                        by_year={int(y): round(float(g.mean()), 4) for y, g in mm.groupby(mm.index.year)},
                        wfe=None if wfe is None else round(wfe, 2), monte_carlo=mc, with_deposits=MP.deposits(mm),
                        passes_spec=bool(wfe is not None and wfe >= 0.60 and mm.median() >= 0.04 and mc["max_dd_95"] > -0.15))
    MP.emit("wfo_mix", res)


if __name__ == "__main__":
    main()
