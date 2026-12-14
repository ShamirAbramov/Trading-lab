"""Robustness checks for the false-breakout study (asked on GitHub issue #3, 14.12.2026), run after the study:
1. Look-ahead invariance on REAL data: random (stock, day, minute) samples, everything after the minute replaced by
   noise; every decision up to that minute must be identical (engine.invariance_check).
2. Fill delay: the chosen configuration (CONFIG="<entry> | <filters>", copied from the study's 'choice' line) filled
   0, 1, 2 and 5 minutes later, development and hold-out, after costs.
3. Fresh period: the minute dataset ends 2026-10-23; a later paper period needs another source (reported as not run).
Prints 'FC {json}'."""
import os
import sys
import time

os.environ.setdefault("REPLAY_GROUPS", "SP500,NAS100,MID_CAP,SMALL_CAP")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import false_breakout_study as FS  # noqa: E402
import replay_run as RR  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tradinglab.replay import engine, experience  # noqa: E402
from tradinglab.strategylab import execution as ex  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

CONFIG = os.environ.get("CONFIG", "break | none")
ENTRY, FILT = [x.strip() for x in CONFIG.split("|")]
DELAYS = (1, 2, 5)
T0 = time.time()
G = {}


def out(tag, obj):
    print("FC " + json.dumps({"tag": tag, "data": obj}, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def init(spy, qqq):
    G.update(SPY=spy, QQQ=qqq)


def inv_worker(sym):
    sd = RR.load(sym)
    if sd is None:
        return dict(checked=0, changed=0)
    return engine.invariance_check(sd, G["SPY"], G["QQQ"], FS.BO, n=8, seed=hash(sym) % 1000, from_date=RR.FROM)


def worker(sym):
    sd = RR.load(sym)
    if sd is None:
        return None
    ents = [ENTRY] + [f"{ENTRY}_d{k}" for k in DELAYS]
    r = engine.replay_stock(sd, G["SPY"], G["QQQ"], FS.BO, from_date=RR.FROM, audit=False,
                            entries=[e for e in ents if e != "break"])
    return r.get("dec")


def main():
    out("config", dict(config=CONFIG, delays=DELAYS))
    syms = RR.universe()
    spy, qqq = RR.load("SPY"), RR.load("QQQ")
    rng = np.random.default_rng(3)
    sample = sorted(rng.choice(syms, size=min(120, len(syms)), replace=False))
    with ProcessPoolExecutor(RR.WORKERS, initializer=init, initargs=(spy, qqq)) as pool:
        tot = dict(checked=0, changed=0)
        for r in pool.map(inv_worker, sample):
            tot["checked"] += r["checked"]
            tot["changed"] += r["changed"]
        out("invariance", dict(stocks=len(sample), **tot))
        parts = []
        futs = [pool.submit(worker, s) for s in syms]
        for fu in as_completed(futs):
            d = fu.result()
            if d:
                parts.append(pd.DataFrame(d))
            if (time.time() - T0) / 60 > 100:
                break
    df = pd.concat(parts, ignore_index=True)
    day64 = df["day"].to_numpy().astype("datetime64[D]")
    case = np.isfinite(df["ret_fixed2r"].to_numpy())
    y = ex.r_multiple(df["ret_fixed2r"].to_numpy(), df["risk_fixed2r"].to_numpy())
    X = experience.vectors({k: df["f_" + k].to_numpy() for k in engine.FEAT_NAMES})
    keep, _, _ = experience.experience_filter(X[case], y[case], df["day"].to_numpy()[case], df["sid"].to_numpy()[case],
                                              backend="faiss")
    df["exp_ok"] = False
    df.loc[np.where(case)[0][keep], "exp_ok"] = True
    M = FS.masks(df)
    m0 = np.ones(len(df), bool)
    for f in ([] if FILT == "none" else FILT.split("+")):
        m0 &= M[f]
    res = []
    for k in (0,) + DELAYS:
        en = ENTRY if k == 0 else f"{ENTRY}_d{k}"
        rc, kc = (("ret_fixed2r", "risk_fixed2r") if en == "break" else ("ret_e_" + en, "risk_e_" + en))
        R = ex.r_multiple(df[rc].to_numpy(), df[kc].to_numpy())
        for p_, pm in (("dev", day64 < FS.DEV_END), ("hold", day64 >= FS.HOLD)):
            m = m0 & pm & np.isfinite(R)
            sm = stats.summary(R[m], df["day"].to_numpy()[m], iters=800)
            res.append(dict(delay_min=k, period=p_, n=sm.get("n"), exp_r=sm.get("exp_r"), ci=[sm.get("ci_lo"), sm.get("ci_hi")]))
    out("fill_delay", res)
    out("fresh_period", dict(run=False, why="minute dataset ends 2026-10-23; Yahoo gives only the last 60 days of 5m bars "
                                            "and FirstRate's free sample only the last 2 weeks"))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
