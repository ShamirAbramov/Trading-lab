"""D3 (pre-registered 2026-12-15 18:05 UTC, before any run): which 0-100 score ranks New York breakouts best?

Data: lab/ml_us/rows-*.json.gz (replays of the live radar). Net R = R - 0.25% / risk%.
Candidates (K = 4), each turned into a score per signal:
  A provisional  brain/score.py factors that a replay row has (cost from risk%, momentum from RVOL and % move,
                 liquidity from RVOL) with today's provisional weights
  B fitted       the same factors, weights fitted on earlier weeks only (logistic regression on "net R > 0",
                 negative weights set to 0, weights rescaled to sum 1)
  C radar        the radar's own score
  D model        gbm on the 12 model features, label "net R > 0" (D1/D5 best)
Honest test, the way the score would be used: walk-forward by week (train on earlier weeks, 1-day embargo); a signal
"passes" if its score >= the 67th percentile of that candidate's earlier out-of-sample scores (first week: its
training scores). Measure per week: average net R of passing signals minus all signals; block bootstrap over weeks;
Bonferroni x4. A candidate is "tested" only if corrected p < 0.05. If several pass, the one with the larger mean gain
wins. Also reported: out-of-sample rank correlation (Spearman) of each score with net R.
Writes lab/research/score_lab.json.
"""
import glob
import gzip
import json
import os
import random
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml, ml_us  # noqa: E402
from tradinglab.brain import score as bscore  # noqa: E402
from tradinglab.core.io import write_json  # noqa: E402

COST_PCT = 0.25
MIN_TRAIN = 300
BOOT = 4000
K = 4
FACT = ("cost", "momentum", "liquidity")


def net_r(r):
    return r["R"] - COST_PCT / max(0.05, r["x"]["risk_pct"])


def facts(r):
    x = r["x"]
    f = bscore.factors(dict(market="us", setup=dict(price=100.0, stop=100.0 * (1 - x["risk_pct"] / 100),
                                                     target=100.0 * (1 + 2 * x["risk_pct"] / 100),
                                                     rvol=x["rvol"], change_pct=x["change_pct"])))
    return [float(f[k] if f[k] is not None else 0.0) for k in FACT]


def provisional(r):
    w = [bscore.WEIGHTS[k] for k in FACT]
    return sum(a * b for a, b in zip(w, facts(r))) / sum(w)


def q67(xs):
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.67 * len(s)))]


def spearman(a, b):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def scorer(name, train):
    if name == "A_provisional":
        return provisional, None
    if name == "C_radar":
        return (lambda r: r["x"]["score"]), None
    y = [1 if net_r(r) > 0 else 0 for r in train]
    if name == "B_fitted":
        m = ml.model_fit("logit", [facts(r) for r in train], y)
        w = [max(0.0, v) for v in m["w"][:len(FACT)]] if "w" in m else None
        if not w or sum(w) == 0:
            w = [1.0] * len(FACT)
        w = [v / sum(w) for v in w]
        return (lambda r: sum(a * b for a, b in zip(w, facts(r)))), w
    m = ml.model_fit("gbm", [ml_us._vec(r["x"]) for r in train], y)
    return (lambda r: ml.model_predict(m, ml_us._vec(r["x"]))), None


def run(rows, name):
    weeks = sorted({ml_us._week(r["day"]) for r in rows})
    oos, diffs, kept, n_all, all_sc, all_y, last_w = [], [], [], 0, [], [], None
    for w in weeks:
        test = [r for r in rows if ml_us._week(r["day"]) == w]
        first = min(r["day"] for r in test)
        before = sorted({r["day"] for r in rows if r["day"] < first})
        train = [r for r in rows if r["day"] < first and (not before or r["day"] != before[-1])]
        if len(train) < MIN_TRAIN:
            continue
        f, wts = scorer(name, train)
        last_w = wts or last_w
        thr = q67(oos) if oos else q67([f(r) for r in train])
        sc = [f(r) for r in test]
        k = [r for r, s in zip(test, sc) if s >= thr]
        oos += sc
        all_sc += sc
        all_y += [net_r(r) for r in test]
        n_all += len(test)
        kept += k
        a = mean(net_r(r) for r in test)
        diffs.append((mean(net_r(r) for r in k) if k else a) - a)
    rnd = random.Random(23)
    bs = sorted(mean(rnd.choice(diffs) for _ in diffs) for _ in range(BOOT))
    p = sum(b <= 0 for b in bs) / BOOT
    return dict(name=name, weeks=len(diffs), n=n_all, kept=len(kept), keep_share=round(len(kept) / n_all, 3),
                kept_avg_net_r=round(mean(net_r(r) for r in kept), 4) if kept else None,
                all_avg_net_r=round(mean(all_y), 4), mean_week_gain=round(mean(diffs), 4),
                ci90=[round(bs[int(.05 * BOOT)], 4), round(bs[int(.95 * BOOT)], 4)],
                weeks_better=sum(d > 0 for d in diffs), p=round(p, 4), p_bonf=round(min(1.0, p * K), 4),
                spearman_oos=round(spearman(all_sc, all_y), 4), fitted_weights=last_w)


def main(home="lab"):
    rows = []
    for p in sorted(glob.glob(os.path.join(home, "ml_us", "rows-*.json.gz"))):
        rows += json.load(gzip.open(p))
    rows = sorted((r for r in rows if r.get("x") and r.get("R") is not None), key=lambda r: r["t"])
    res = [run(rows, n) for n in ("A_provisional", "B_fitted", "C_radar", "D_model")]
    passed = [r for r in res if r["p_bonf"] < 0.05]
    win = max(passed, key=lambda r: r["mean_week_gain"])["name"] if passed else None
    doc = dict(n=len(rows), first=rows[0]["day"], last=rows[-1]["day"], candidates=res, winner=win,
               fact_names=list(FACT))
    write_json(os.path.join(home, "research", "score_lab.json"), doc)
    for r in res:
        print(r)
    print("winner:", win)


if __name__ == "__main__":
    main()
