"""FULL-HISTORY version (wfo_full.py), PRE-REGISTERED 2026-12-22 ~21:35 UTC, before any result. Same engine as
below, with three changes made for honesty, fixed before running: (1) data from the frozen release data-2026-12-22
(not expiring artifacts); (2) the crypto rule as the paper book trades it: the FIRST 3 fills of each UTC day in time
(the research summed a random 3) and OKX fees (maker 0.08% entry/target, taker 0.10% stop/time); (3) out-of-sample
from 2018-03 to 2026-11 and the crypto/New York split set each month by inverse volatility of the previous 12 months
of the chosen sets (no fixed 62.9/37.1, which was fitted on 2017-2022). Same pass gates.

Rolling walk-forward + Monte Carlo on the crypto + New York mix (owner 22.12 pasted spec "wfo_engine.py /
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
import types  # noqa: E402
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


def release(label, dest):
    """Frozen dataset from the release data-2026-12-22 (data-store workflow)."""
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["gh", "release", "download", "data-2026-12-22", "-R", os.environ["GITHUB_REPOSITORY"], "-p",
                    f"{label}.tar*", "-D", "/tmp/rel", "--clobber"], check=True,
                   env=dict(os.environ, GH_TOKEN=os.environ["GITHUB_TOKEN"]))
    parts = sorted(f for f in os.listdir("/tmp/rel") if f.startswith(label + ".tar"))
    subprocess.run(f"cat {' '.join('/tmp/rel/' + p for p in parts)} | tar -x -C {dest}", shell=True, check=True)
    for p in parts:
        os.remove("/tmp/rel/" + p)
    return dest


def patched_mp():
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "monthly_paths.py")).read()
    a = "fee, rng = 0.001, np.random.default_rng(0)"
    b = "trades.append((t[k], r - 2 * fee))"
    c = 'sa = a.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["r"].sum() / 3'
    assert a in src and b in src and c in src
    src = src.replace(a, "fee, rng = 0.0, np.random.default_rng(0)")
    src = src.replace(b, "trades.append((t[k], r - 0.0008 - (0.0008 if r == tp else 0.0010)))")
    src = src.replace(c, 'sa = a.sort_values("t").groupby("d").head(3).groupby("d")["r"].sum() / 3')
    mod = types.ModuleType("mp_full")
    mod.__dict__.update(__name__="mp_full", __file__=os.path.join(here, "monthly_paths.py"))
    exec(compile(src, "mp_full", "exec"), mod.__dict__)
    return mod


def main():
    cap = {}
    M = patched_mp()
    M.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    M.t1(release("crypto_binance_bitstamp_2011_2026", "/tmp/cr"))
    MP.judge = lambda name, cands, k=3: cap.__setitem__(name, cands)
    fx = MP.etf_daily(release("ny_1m_fixed39_2016_2026", "/tmp/fx"))
    fx["date"] = pd.to_datetime(fx["date"])
    MP.t2(fx)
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

    months = pd.period_range("2018-03", "2026-11", freq="M")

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
        a12 = (m - 12).to_timestamp()
        b12 = m.to_timestamp()
        vc = C[c][(C[c].index >= a12) & (C[c].index < b12)].std()
        vn = N[n][(N[n].index >= a12) & (N[n].index < b12)].std()
        ic, inn = (1 / vc if vc and vc > 0 else 0.0), (1 / vn if vn and vn > 0 else 0.0)
        w0c = ic / (ic + inn) if ic + inn > 0 else 0.5
        wc, wn = w0c * (0.5 if cdef else 1.0), (1 - w0c) * (0.5 if ndef else 1.0)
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
    res = dict(oos="2018-03..2026-11", picks=log[-12:], defensive_months=dict(crypto=sum(x["crypto_defensive"] for x in log),
                                                     ny=sum(x["ny_defensive"] for x in log), of=len(log)))
    for lab in ("crypto", "ny", "mix"):
        r = pd.concat(oos[lab]).sort_index()
        r = r.groupby(r.index).sum()
        mm = MP.months(r, "2018-03", "2026-11")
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
    # context, not part of the verdict: the paper book's fixed mix with the same honest crypto rule
    cfix = C["x0.03_tp0.04_sl0.08_h6"]
    nfix = N["SOXL"]
    idx = cfix.index.union(nfix.index)
    fixmix = W_C * cfix.reindex(idx, fill_value=0.0) + W_N * nfix.reindex(idx, fill_value=0.0)
    fm = MP.months(fixmix[fixmix.index >= "2018-03-01"], "2018-03", "2026-11")
    cm = MP.months(cfix[cfix.index >= "2018-03-01"], "2018-03", "2026-11")
    res["paper_book_fixed_mix_context"] = dict(avg_month=round(float(fm.mean()), 4), median_month=round(float(fm.median()), 4),
                                               worst_month=round(float(fm.min()), 4),
                                               by_year={int(y): round(float(g.mean()), 4) for y, g in fm.groupby(fm.index.year)},
                                               crypto_alone_by_year={int(y): round(float(g.mean()), 4) for y, g in cm.groupby(cm.index.year)},
                                               note="2018-2022 overlap the years the 62.9/37.1 split and the variant were fitted on")
    MP.emit("wfo_full", res)


if __name__ == "__main__":
    main()
