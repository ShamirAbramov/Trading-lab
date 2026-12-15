"""Item 10 (Trading-lab-collab#1): are the ML "chance of profit" numbers calibrated out of sample?

Data: lab/ml_us/rows-*.json.gz (New York breakout replays, features known at the signal, y = trade made money).
1. Model probabilities out of sample: for each week, fit the same logistic model the live system uses (ml.model_fit
   "logit" on ml_us features) on all EARLIER weeks only, predict this week.
2. Calibration out of sample: brain.calibrate.walk_forward (Platt and isotonic) fitted on earlier OOS predictions
   only, applied to the next week.
Writes lab/research/calibration.json. Run: python -m experiments.brain_calibration [--home lab]
"""
import argparse
import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml, ml_us  # noqa: E402
from tradinglab.brain import calibrate  # noqa: E402
from tradinglab.core.io import write_json  # noqa: E402

MIN_TRAIN = 300


def main(home="lab"):
    rows = []
    for p in sorted(glob.glob(os.path.join(home, "ml_us", "rows-*.json.gz"))):
        rows += json.load(gzip.open(p))
    rows = sorted((r for r in rows if r.get("x") and r.get("y") is not None), key=lambda r: r["t"])
    weeks = sorted({ml_us._week(r["day"]) for r in rows})
    wk = {w: i for i, w in enumerate(weeks)}
    p, y, blk = [], [], []
    for w in weeks:
        train = [r for r in rows if ml_us._week(r["day"]) < w]
        test = [r for r in rows if ml_us._week(r["day"]) == w]
        if len(train) < MIN_TRAIN or not test:
            continue
        m = ml.model_fit("logit", [ml_us._vec(r["x"]) for r in train], [r["y"] for r in train])
        for r in test:
            p.append(ml.model_predict(m, ml_us._vec(r["x"])))
            y.append(int(r["y"]))
            blk.append(wk[w])
    out = dict(data="lab/ml_us rows (New York breakout replays)", rows=len(rows), weeks=len(weeks),
               oos_predictions=len(p), first_week=weeks[0] if weeks else None, last_week=weeks[-1] if weeks else None,
               model_oos=calibrate.metrics(p, y) if p else None,
               model_oos_verdict=calibrate.verdict(calibrate.metrics(p, y)) if p else "too_few",
               platt=calibrate.walk_forward(p, y, blk, "platt"), isotonic=calibrate.walk_forward(p, y, blk, "isotonic"),
               rule=dict(min_test=calibrate.MIN_TEST, max_ece=calibrate.MAX_ECE, needs_brier_below_base=True))
    write_json(os.path.join(home, "research", "calibration.json"), out, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default="lab")
    o = main(ap.parse_args().home)
    print(json.dumps({k: o[k] for k in ("rows", "weeks", "oos_predictions", "model_oos", "model_oos_verdict")}))
    for k in ("platt", "isotonic"):
        print(k, o[k].get("verdict"), json.dumps(o[k].get("calibrated")))
