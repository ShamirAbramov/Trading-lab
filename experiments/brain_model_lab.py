"""D1 (pre-registered 2026-12-15 12:45 UTC, before any run): can the New York breakout model rank trades usefully?

Data: lab/ml_us/rows-*.json.gz (replays of the live radar rules; features known at the signal; R = result in risk
units). Net R = R - COST_PCT / risk_pct (round-trip cost in R units). Walk-forward by week: train on all earlier weeks
(>= MIN_TRAIN rows), score this week. Success measure, decided now: per week, (average net R of the top third by
model score) - (average net R of all signals that week); block bootstrap over weeks; one-sided p; Bonferroni over
the K variants below. A variant "helps" only if the corrected p < 0.05 AND its top third is net positive.

Variants (K = 6): logit / gbm on the current 12 features with label "win" (current live model) or "net win";
logit / gbm on 12 + 5 engineered features with label "net win".
Writes lab/research/model_lab.json.
"""
import argparse
import glob
import gzip
import json
import math
import os
import random
import sys
from datetime import datetime
from statistics import mean
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml, ml_us  # noqa: E402
from tradinglab.core.io import write_json  # noqa: E402

COST_PCT = 0.25
MIN_TRAIN = 300
BOOT = 4000
ET = ZoneInfo("America/New_York")


def net_r(r):
    return r["R"] - COST_PCT / max(0.05, r["x"]["risk_pct"])


def extra(r):
    x, t = r["x"], datetime.fromisoformat(r["t"]).astimezone(ET)
    mins = (t.hour * 60 + t.minute) - (9 * 60 + 30)
    return [math.log1p(max(0.0, x["rvol"])), x["change_pct"] / max(0.5, x["vol20"]), abs(x["gap_open_pct"]),
            x["above_vwap_pct"] / max(0.1, x["risk_pct"]), 1.0 if mins < 60 else 0.0]


def vec(r, eng):
    v = ml_us._vec(r["x"])
    return v + extra(r) if eng else v


VARIANTS = [("logit_win", "logit", "win", False), ("gbm_win", "gbm", "win", False),
            ("logit_net", "logit", "net", False), ("gbm_net", "gbm", "net", False),
            ("logit_net_eng", "logit", "net", True), ("gbm_net_eng", "gbm", "net", True)]


def run(rows):
    weeks = sorted({ml_us._week(r["day"]) for r in rows})
    out = {}
    for name, kind, label, eng in VARIANTS:
        diffs, preds, ys, tops = [], [], [], []
        for w in weeks:
            tr = [r for r in rows if ml_us._week(r["day"]) < w]
            te = [r for r in rows if ml_us._week(r["day"]) == w]
            if len(tr) < MIN_TRAIN or len(te) < 6:
                continue
            yl = [int(r["y"]) if label == "win" else int(net_r(r) > 0) for r in tr]
            m = ml.model_fit(kind, [vec(r, eng) for r in tr], yl)
            p = [ml.model_predict(m, vec(r, eng)) for r in te]
            order = sorted(range(len(te)), key=lambda i: -p[i])
            top = [net_r(te[i]) for i in order[:len(te) // 3]]
            diffs.append(mean(top) - mean(net_r(r) for r in te))
            tops += top
            preds += p
            ys += [int(net_r(r) > 0) for r in te]
        rnd = random.Random(5)
        bm = sorted(mean(rnd.choices(diffs, k=len(diffs))) for _ in range(BOOT)) if diffs else []
        p_one = sum(1 for x in bm if x <= 0) / len(bm) if bm else 1.0
        out[name] = dict(weeks=len(diffs), mean_weekly_gain_R=round(mean(diffs), 4) if diffs else None,
                         ci90=[round(bm[int(.05 * BOOT)], 4), round(bm[int(.95 * BOOT)], 4)] if bm else None,
                         weeks_better=sum(1 for d in diffs if d > 0), p_one_sided=round(p_one, 4),
                         p_bonferroni=round(min(1.0, p_one * len(VARIANTS)), 4),
                         top_third_net_R=round(mean(tops), 4) if tops else None,
                         auc_net_win=round(ml.auc(preds, ys), 4) if preds and len(set(ys)) > 1 else None)
        v = out[name]
        v["verdict"] = "helps" if v["p_bonferroni"] < 0.05 and (v["top_third_net_R"] or -1) > 0 else "does_not_help"
    return out


def main(home="lab"):
    rows = []
    for p in sorted(glob.glob(os.path.join(home, "ml_us", "rows-*.json.gz"))):
        rows += json.load(gzip.open(p))
    rows = sorted((r for r in rows if r.get("x") and r.get("R") is not None), key=lambda r: r["t"])
    allnet = [net_r(r) for r in rows]
    res = dict(registered="2026-12-15T12:45:00Z", rows=len(rows), weeks=len({ml_us._week(r["day"]) for r in rows}),
               all_signals_net_R=round(mean(allnet), 4), cost_pct=COST_PCT, variants=run(rows),
               baseline="constant score: top third = all signals, gain 0 by definition")
    write_json(os.path.join(home, "research", "model_lab.json"), res, indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default="lab")
    r = main(ap.parse_args().home)
    print(json.dumps({k: r[k] for k in ("rows", "weeks", "all_signals_net_R")}))
    for k, v in r["variants"].items():
        print(k, json.dumps(v))
