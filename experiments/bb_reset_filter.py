"""Bollinger squeeze: bands reset each session (branch ai/bb-squeeze-fresh) vs main (bands carried from yesterday),
plus a fake-edge check of an experimental entry filter.

1. Compare: the same data, folds, costs and research risk as experiments/exits.py (walk-forward, trades entered in
   test folds 1..k only). Mean R after costs, win rate, per fold, and a day-clustered bootstrap 95% interval.
2. Filter: a small logistic-regression filter on 6 entry features computed only from bars BEFORE the entry
   (minutes from the open, move since the open, last-bar return, volume vs the last 20 bars, 20-bar range, distance
   from the 20-bar mean). Walk-forward: for each test fold it is trained on trades entered before that fold, and
   takes a test trade only when its predicted win chance beats the training win rate.
3. Fake-edge checks: (a) the same filter trained on shuffled outcomes (features say nothing): the spread of the
   "edge" it shows is what luck alone gives; (b) run with --synthetic: random-walk prices, where any edge is fake.

Usage (GitHub Actions, real data): python experiments/bb_reset_filter.py
Local smoke test:                  python experiments/bb_reset_filter.py --synthetic --n 12
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from statistics import mean

try:
    import numpy as np
except ImportError:                                   # the experiment runner has a bare Python
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy"])
    import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exits import engine_cfg, load, log  # noqa: E402
from tradinglab.backtest.research import _fold_bounds, _run  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402

VARIANTS = {"branch_fresh_bands": {}, "main_old_bands": dict(fresh_bands=False)}
FEATS = ["min_from_open", "ret_since_open", "last_bar_ret", "vol_ratio20", "range20_pct", "z20"]


def features(bars, times, entry_time):
    i = bisect.bisect_left(times, entry_time) - 1       # last bar that CLOSED before the entry
    if i < 21:
        return None
    b = bars[i]
    et = cal.to_et(entry_time)
    day = et.date()
    j = i
    while j > 0 and cal.to_et(bars[j - 1].time).date() == day:
        j -= 1
    op = bars[j].open
    win = bars[i - 19:i + 1]
    closes = [x.close for x in win]
    m = mean(closes)
    sd = float(np.std(closes)) or 1e-9
    vavg = mean(x.volume for x in bars[i - 20:i]) or 1e-9
    return [et.hour * 60 + et.minute - (9 * 60 + 30), 100 * (b.close / op - 1) if op else 0.0,
            100 * (b.close / bars[i - 1].close - 1), b.volume / vavg,
            100 * (max(x.high for x in win) - min(x.low for x in win)) / b.close, (b.close - m) / sd]


def summ(trades, bounds, rng, boot=2000):
    rs = [t["r"] for t in trades]
    if not rs:
        return dict(n=0)
    by_day = defaultdict(list)
    for t in trades:
        by_day[t["day"]].append(t["r"])
    days = list(by_day)
    bs = []
    for _ in range(boot):
        pick = [by_day[days[rng.randrange(len(days))]] for _ in days]
        flat = [r for g in pick for r in g]
        bs.append(mean(flat))
    bs.sort()
    folds = []
    for a, b in bounds:
        fr = [t["r"] for t in trades if t["t"] >= a and (b is None or t["t"] < b)]
        folds.append(round(mean(fr), 3) if fr else None)
    return dict(n=len(rs), mean_r=round(mean(rs), 3), win_pct=round(100 * sum(r > 0 for r in rs) / len(rs), 1),
                sum_r=round(sum(rs), 1), ci95=[round(bs[int(0.025 * boot)], 3), round(bs[int(0.975 * boot)], 3)],
                folds=folds, days=len(days))


def fit_predict(Xtr, ytr, Xte, l2=1.0, steps=300, lr=0.1):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w, b0 = np.zeros(A.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A @ w + b0)))
        g = p - ytr
        w -= lr * (A.T @ g / len(ytr) + l2 * w / len(ytr))
        b0 -= lr * g.mean()
    return 1 / (1 + np.exp(-(B @ w + b0)))


def filter_edge(alltr, bounds, shuffle_rng=None):
    """Walk-forward filter. Returns (taken trades in test folds, edge = mean R taken - mean R all, in test folds)."""
    taken, tested = [], []
    for a, b in bounds:
        tr = [t for t in alltr if t["t"] < a]
        te = [t for t in alltr if t["t"] >= a and (b is None or t["t"] < b)]
        if len(tr) < 20 or not te:
            continue
        ytr = np.array([1.0 if t["r"] > 0 else 0.0 for t in tr])
        if shuffle_rng is not None:
            shuffle_rng.shuffle(ytr)
        p = fit_predict(np.array([t["x"] for t in tr]), ytr, np.array([t["x"] for t in te]))
        tested += te
        taken += [t for t, q in zip(te, p) if q > ytr.mean()]
    if not tested or not taken:
        return taken, None
    return taken, mean(t["r"] for t in taken) - mean(t["r"] for t in tested)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--years", type=float, default=1)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--perms", type=int, default=300)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    series = load("day", args)
    cfg = engine_cfg("day")
    bounds, _ = _fold_bounds(series, args.folds)
    bars = {s.symbol: s.bars for s in series}
    times = {s.symbol: [b.time for b in s.bars] for s in series}
    rng = random.Random(7)
    doc = dict(synthetic=args.synthetic, symbols=len(series), folds=[(a.isoformat(), b and b.isoformat()) for a, b in bounds],
               variants={})
    for vname, params in VARIANTS.items():
        raw = _run(cfg, "bb_squeeze", params, series)
        alltr = []
        for t in raw:
            if t["reason"] == "end_of_data" or t["r_multiple"] is None:
                continue
            et = datetime.fromisoformat(t["entry_time"])
            x = features(bars[t["symbol"]], times[t["symbol"]], et)
            if x is None:
                continue
            alltr.append(dict(t=et, day=cal.to_et(et).date().isoformat(), r=t["r_multiple"], x=x))
        oos = [t for t in alltr if t["t"] >= bounds[0][0]]
        taken, edge = filter_edge(alltr, bounds)
        null = []
        prng = np.random.default_rng(11)
        for _ in range(args.perms):
            _, e = filter_edge(alltr, bounds, shuffle_rng=prng)
            if e is not None:
                null.append(e)
        null.sort()
        v = dict(all=summ(oos, bounds, rng), filtered=summ([t for t in taken], bounds, rng),
                 filter_edge_r=None if edge is None else round(edge, 3),
                 null_edge=dict(n=len(null), mean=round(mean(null), 3) if null else None,
                                p95=round(null[int(0.95 * len(null))], 3) if null else None,
                                p_value=round(sum(e >= edge for e in null) / len(null), 3) if null and edge is not None else None))
        doc["variants"][vname] = v
        log(vname, json.dumps(v))
    a, b = (doc["variants"][k]["all"] for k in VARIANTS)
    if a.get("n") and b.get("n"):
        doc["diff_branch_minus_main_mean_r"] = round(a["mean_r"] - b["mean_r"], 3)
    with open(os.path.join(args.out, "bb_reset_filter.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
