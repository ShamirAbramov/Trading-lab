"""False-breakout filter study on the Historical Market Replay (owner 14.12.2026, after the first replay found that
76% of breakout trades fall back under the level within 30 minutes and lose -0.43R).

PRE-REGISTERED (written before this script was ever run; nothing below is changed after reading results):
- Decisions: the replay's long breakout strategies (opening + intraday families), every stock-day, point in time.
- Configurations = entry method x filter set. Entry: break (next minute), confirm (a further 5-minute close above the
  level), retest (pull back to the level and close above it) - the strategy lab's own entry rules.
  Filters, each known at the decision moment:
    rvol   signal-bar relative volume >= 2
    dvol   dollar volume of the last 5 minutes >= $1M
    index  SPY and QQQ both above their VWAP
    early  decision within the first 60 minutes
    late   decision after the first 30 minutes
    notext price at most 1.5 x ATR5 above VWAP
    rs     stronger than QQQ since the open
    gap    gap >= 2%
    exp    the 50 most similar earlier decisions (same strategy, outcomes known before that day) averaged > 0R
  Sets: none, each single filter, every pair -> 3 x 46 = 138 configurations.
- Choice uses DEVELOPMENT only (2023-01-01..2025-06-30): the configuration with the highest mean R after costs among
  those with >= 300 trades. It 'passes' only if its development mean R > 0 AND its Benjamini-Hochberg adjusted
  p-value across all 138 configurations is < 0.10 (one-sided, day bootstrap).
- HOLD-OUT (2025-07-01..2026-10-23) is read once, for the chosen configuration (also reported if it did not pass).
  The next two by development rank are printed for information only, labelled as not chosen.
- Costs: 0.05% slippage per side + 0.15% fees round trip (Trading-Lab's model), 2R target, stop, 15:55 exit.
Prints 'FB {json}'."""
import os
import sys
import time

os.environ.setdefault("REPLAY_GROUPS", "SP500,NAS100,MID_CAP,SMALL_CAP")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_run as RR  # noqa: E402  (installs pandas/pyarrow/faiss, gives load/universe)
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tradinglab.replay import engine, experience  # noqa: E402
from tradinglab.strategylab import execution as ex  # noqa: E402
from tradinglab.strategylab import portfolio as pf  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402
from tradinglab.strategylab import strategies as st  # noqa: E402

BO = [s["id"] for s in st.SPECS if s["side"] > 0 and s["family"] in ("opening", "intraday")
      and s["id"] not in ("red_green", "vwap_reclaim", "first_pullback")]   # breakout-type longs only
ENTRIES = ("break", "confirm", "retest")
FILTERS = ("rvol", "dvol", "index", "early", "late", "notext", "rs", "gap", "exp")
DEV_END, HOLD = np.datetime64("2025-07-01"), np.datetime64("2025-07-01")
BUDGET = float(os.environ.get("FB_BUDGET_MIN", "95"))
T0 = time.time()
G = {}


def out(tag, obj):
    print("FB " + json.dumps({"tag": tag, "data": obj}, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def init(spy, qqq):
    G.update(SPY=spy, QQQ=qqq)


def worker(sym):
    try:
        sd = RR.load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    r = engine.replay_stock(sd, G["SPY"], G["QQQ"], BO, from_date=RR.FROM, audit=False, entries=("confirm", "retest"))
    return dict(sym=sym, dec=r.get("dec"))


def masks(df):
    nz = lambda c, v=np.nan: np.nan_to_num(df["f_" + c].to_numpy(dtype=float), nan=v)  # noqa: E731
    return dict(rvol=nz("rvol_bar", 0) >= 2, dvol=nz("dvol5_m", 0) >= 1.0,
                index=(nz("spy_above", 0) == 1) & (nz("qqq_above", 0) == 1), early=nz("minute", 999) <= 60,
                late=nz("minute", 0) > 30, notext=nz("ext", 99) <= 1.5, rs=nz("rs", -1) > 0, gap=nz("gap", 0) >= 0.02,
                exp=df["exp_ok"].to_numpy())


def main():
    out("preregistered", dict(strategies=BO, entries=ENTRIES, filters=FILTERS, configs=3 * (1 + 9 + 36),
                              rule="best dev mean R with n>=300; pass if dev mean>0 and BH q<0.10; hold-out once"))
    syms = RR.universe()
    spy, qqq = RR.load("SPY"), RR.load("QQQ")
    parts = []
    with ProcessPoolExecutor(RR.WORKERS, initializer=init, initargs=(spy, qqq)) as pool:
        futs = [pool.submit(worker, s) for s in syms]
        done = 0
        for fu in as_completed(futs):
            done += 1
            r = fu.result()
            if r.get("dec"):
                parts.append(pd.DataFrame(r["dec"]))
            if done % 250 == 0:
                out("progress", dict(done=done, of=len(syms), minutes=round((time.time() - T0) / 60, 1)))
            if (time.time() - T0) / 60 > BUDGET:
                out("budget", dict(stopped_after=done))
                for f2 in futs:
                    f2.cancel()
                break
    df = pd.concat(parts, ignore_index=True)
    df["strategy"] = np.array(BO)[df["sid"].to_numpy()]
    df["R_break"] = ex.r_multiple(df["ret_fixed2r"].to_numpy(), df["risk_fixed2r"].to_numpy())
    for en in ("confirm", "retest"):
        df["R_" + en] = ex.r_multiple(df["ret_e_" + en].to_numpy(), df["risk_e_" + en].to_numpy())
    day64 = df["day"].to_numpy().astype("datetime64[D]")
    dev, hold = day64 < DEV_END, day64 >= HOLD
    # experience filter (break outcomes as experience; outcomes known before the day)
    case = np.isfinite(df["R_break"].to_numpy())
    X = experience.vectors({k: df["f_" + k].to_numpy() for k in engine.FEAT_NAMES})
    try:
        import faiss  # noqa: F401
        be = "faiss"
    except Exception:  # noqa: BLE001
        be = "numpy"
    keep, _, _ = experience.experience_filter(X[case], df["R_break"].to_numpy()[case], df["day"].to_numpy()[case],
                                              df["sid"].to_numpy()[case], backend=be)
    df["exp_ok"] = False
    df.loc[np.where(case)[0][keep], "exp_ok"] = True
    M = masks(df)
    bo_false = df["post_bo_false"].to_numpy() == 1
    out("data", dict(decisions=len(df), stocks=int(df.sym.nunique()), dev_days=int(df.day[dev].nunique()),
                     hold_days=int(df.day[hold].nunique()), false_bo_share=round(float(bo_false[case].mean()), 3),
                     minutes=round((time.time() - T0) / 60, 1)))
    sets = [()] + [(f,) for f in FILTERS] + list(combinations(FILTERS, 2))
    rows = []
    for en in ENTRIES:
        Rc = df["R_" + en].to_numpy()
        for fs in sets:
            m = np.isfinite(Rc)
            for f in fs:
                m = m & M[f]
            md = m & dev
            if md.sum() < 30:
                continue
            sm = stats.summary(Rc[md], df["day"].to_numpy()[md], iters=600)
            rows.append(dict(entry=en, filters="+".join(fs) or "none", n=sm["n"], exp_r=sm["exp_r"], p=sm["p"],
                             ci=[sm["ci_lo"], sm["ci_hi"]], win=sm["win"], false_bo=round(float(bo_false[md].mean()), 3)))
    q = stats.bh([r["p"] for r in rows])
    for r, qq in zip(rows, q):
        r["q"] = round(float(qq), 4)
    rows.sort(key=lambda r: -r["exp_r"])
    out("dev_table_top15", rows[:15])
    out("dev_baseline", [r for r in rows if r["filters"] == "none"])
    elig = [r for r in rows if r["n"] >= 300]
    chosen = elig[0] if elig else None
    passed = bool(chosen and chosen["exp_r"] > 0 and chosen["q"] < 0.10)
    out("choice", dict(configs_tested=len(rows), chosen=chosen, passed=passed))

    def hold_eval(r, label):
        Rc = df["R_" + r["entry"]].to_numpy()
        m = np.isfinite(Rc) & hold
        for f in ([] if r["filters"] == "none" else r["filters"].split("+")):
            m = m & M[f]
        sm = stats.summary(Rc[m], df["day"].to_numpy()[m], iters=2000)
        base = np.isfinite(df["R_break"].to_numpy()) & hold
        b = stats.summary(df["R_break"].to_numpy()[base], df["day"].to_numpy()[base], iters=600)
        x = df[m]
        en = r["entry"]
        rc, kc, fc, xc = (("ret_fixed2r", "risk_fixed2r", "fill", "xm_fixed2r") if en == "break" else
                          ("ret_e_" + en, "risk_e_" + en, "fill_e_" + en, "xm_e_" + en))
        acct = pf.run(x["day"].to_numpy(), x["sym"].to_numpy(), x[fc].to_numpy(), x[xc].to_numpy(), x[rc].to_numpy(),
                      x[kc].to_numpy()) if len(x) else {}
        out("holdout", dict(label=label, config=f"{r['entry']} | {r['filters']}", n=sm.get("n"), exp_r=sm.get("exp_r"),
                            ci=[sm.get("ci_lo"), sm.get("ci_hi")], p=sm.get("p"), win=sm.get("win"),
                            false_bo=round(float(bo_false[m].mean()), 3) if m.any() else None,
                            baseline_break_all=dict(n=b.get("n"), exp_r=b.get("exp_r")),
                            account={k: v for k, v in acct.items() if not k.startswith("_") and k != "mc"}))
    if chosen:
        hold_eval(chosen, "chosen" + ("" if passed else " (did NOT pass the development gate)"))
        for r in elig[1:3]:
            hold_eval(r, "information only, not chosen")
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
