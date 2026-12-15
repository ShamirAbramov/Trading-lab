"""D5 test 2 (pre-registered 2026-12-15 17:30 UTC, before any run): the New York breakout model, judged the way it would
really be used, plus how much data an honest answer needs.

D1 (experiments/brain_model_lab.py) picked the top third of each week AFTER the week was over, which a live system
cannot do (Codex review, collab #1, 13:07). Here the model must decide each signal as it comes:
  - walk-forward by week; train on earlier weeks only, with a 1-trading-day embargo before the test week;
  - keep a signal if its score >= a threshold fixed before the week: the 67th percentile of the model's earlier
    out-of-sample scores (first test week: of its training-set scores).
Variants (K = 2): gbm with label "net R > 0" (D1's best); gbm with label "net R > 0.5" (a meaningful win, not a
scratch). Net R = R - 0.25% / risk%.
Measure: average net R of kept signals vs all signals, per week; block bootstrap over weeks; Bonferroni x2.
Helps only if corrected p < 0.05 AND kept signals are net positive.
Sample size: from the spread of net R, how many trades are needed to see a +0.1R / +0.2R per-trade improvement at
80% power (one-sided 5%), and how many weeks that is at today's signal rate.
Writes lab/research/train_us_frozen.json.
"""
import glob
import gzip
import json
import os
import random
import sys
from datetime import date, timedelta
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml, ml_us  # noqa: E402
from tradinglab.core.io import write_json  # noqa: E402

COST_PCT = 0.25
MIN_TRAIN = 300
BOOT = 4000
K = 2


def net_r(r):
    return r["R"] - COST_PCT / max(0.05, r["x"]["risk_pct"])


def q67(xs):
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.67 * len(s)))]


def run(rows, cut):
    weeks = sorted({ml_us._week(r["day"]) for r in rows})
    oos, diffs, kept_all, n_all, per = [], [], [], 0, []
    for w in weeks:
        test = [r for r in rows if ml_us._week(r["day"]) == w]
        first = min(r["day"] for r in test)
        days_before = sorted({r["day"] for r in rows if r["day"] < first})
        embargo = days_before[-1] if days_before else None          # drop the last trading day before the week
        train = [r for r in rows if r["day"] < first and r["day"] != embargo]
        if len(train) < MIN_TRAIN:
            continue
        y = [1 if net_r(r) > cut else 0 for r in train]
        if len(set(y)) < 2:
            continue
        m = ml.model_fit("gbm", [ml_us._vec(r["x"]) for r in train], y)
        thr = q67(oos) if oos else q67([ml.model_predict(m, ml_us._vec(r["x"])) for r in train])
        sc = [ml.model_predict(m, ml_us._vec(r["x"])) for r in test]
        kept = [r for r, p in zip(test, sc) if p >= thr]
        oos += sc
        n_all += len(test)
        kept_all += kept
        a = mean(net_r(r) for r in test)
        k = mean(net_r(r) for r in kept) if kept else a
        diffs.append(k - a)
        per.append(dict(week=w, n=len(test), kept=len(kept), all=round(a, 3), kept_avg=round(k, 3)))
    rnd = random.Random(5)
    bs = sorted(mean(rnd.choice(diffs) for _ in diffs) for _ in range(BOOT))
    p = sum(b <= 0 for b in bs) / BOOT
    scored = [r for r in rows if ml_us._week(r["day"]) in {x["week"] for x in per}]
    kept_avg = mean(net_r(r) for r in kept_all) if kept_all else None
    return dict(label_cut=cut, weeks=len(per), n=n_all, kept=len(kept_all), keep_share=round(len(kept_all) / n_all, 3),
                all_avg=round(mean(net_r(r) for r in scored), 4), kept_avg=round(kept_avg, 4) if kept_avg is not None else None,
                mean_week_gain=round(mean(diffs), 4), ci90=[round(bs[int(.05 * BOOT)], 4), round(bs[int(.95 * BOOT)], 4)],
                weeks_better=sum(d > 0 for d in diffs), p=round(p, 4), p_bonf=round(min(1, p * K), 4),
                verdict="helps" if (min(1, p * K) < 0.05 and kept_avg is not None and kept_avg > 0) else "does_not_help",
                per_week=per)


def power(rows):
    sd = pstdev([net_r(r) for r in rows])
    days = len({r["day"] for r in rows})
    per_week = len(rows) / max(1, days) * 5
    out = dict(sd_net_r=round(sd, 3), signals_per_week=round(per_week, 1))
    for d in (0.1, 0.2):
        n = ((1.645 + 0.842) * sd / d) ** 2            # trades needed in the kept group (one-sample, vs a known mean)
        out[f"trades_for_{d}R"] = int(n)
        out[f"weeks_for_{d}R_if_keep_third"] = round(n / (per_week / 3), 1)
    return out


def main(home="lab"):
    rows = []
    for p in sorted(glob.glob(os.path.join(home, "ml_us", "rows-*.json.gz"))):
        rows += json.load(gzip.open(p))
    rows = sorted((r for r in rows if r.get("x") and r.get("R") is not None), key=lambda r: r["t"])
    doc = dict(n=len(rows), first=rows[0]["day"], last=rows[-1]["day"],
               variants=[run(rows, 0.0), run(rows, 0.5)], power=power(rows))
    write_json(os.path.join(home, "research", "train_us_frozen.json"), doc)
    for v in doc["variants"]:
        print({k: v[k] for k in v if k != "per_week"})
    print(doc["power"])


if __name__ == "__main__":
    main()
