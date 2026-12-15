"""D5 test 1 (pre-registered 2026-12-15 17:30 UTC, before any run): meta-labeling on the Tel Aviv gap trade.

Primary model (M1) = the live rule on CLEAN daily bars (ml_tase.bad_bar dropped): gap 1-6%, skip stocks whose
last-20 record is negative (experiments/tase_skip_clean.py: +0.126%/trade, n=1158).
Secondary model (M2) = a classifier that sees only M1's trades and answers "will this one make money?"
(label: result after 0.2% cost > 0; result = sell at the New York price if reached, else the close).
Features: the 16 ml_tase features (all known at the Tel Aviv open).

Honest test: walk-forward by quarter. M2 is trained only on M1 trades from earlier quarters (>= 200), with a 5
trading-day embargo before the test quarter. The keep threshold is fixed BEFORE the quarter: the median of M2's
out-of-sample scores from earlier quarters (first test quarter: the median of its training-set scores).
Variants (K = 2): logit, gbm. Measure per quarter: average result of trades M2 keeps minus average of all M1 trades;
block bootstrap over quarters (90% interval), one-sided p, Bonferroni x2.
Helps only if: corrected p < 0.05 AND the kept trades average more than M1 AND keep at least 30% of M1's trades.
Paper research only. Writes out/meta_tase.json; prints RESULT_JSON.
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_skip_clean import signals  # noqa: E402
from tradinglab import ml, ml_tase  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

MIN_TRAIN = 200
EMBARGO_DAYS = 7          # calendar days (~5 trading days)
BOOT = 4000
K = 2


def quarter(d):
    return f"{d[:4]}Q{(int(d[5:7]) - 1) // 3 + 1}"


def build(D):
    rows = {(r["day"], r["symbol"]): r for r in ml_tase.samples(D)}        # clean (bad bars dropped), features
    prim = []
    for s in signals(D, clean=True):                                       # gap < 6, tp100 result, roll20
        if s["roll20"] is not None and s["roll20"] < 0:
            continue
        f = rows.get((s["day"], s["sym"]))
        if f is None:
            continue
        prim.append(dict(day=s["day"], sym=s["sym"], x=f["x"], res=s["tp100"], y=1 if s["tp100"] > 0 else 0))
    prim.sort(key=lambda r: (r["day"], r["sym"]))
    return prim


def run(prim, kind):
    qs = sorted({quarter(r["day"]) for r in prim})
    oos_scores, diffs, kept_all, per_q = [], [], [], []
    n_all = 0
    for q in qs:
        test = [r for r in prim if quarter(r["day"]) == q]
        start = min(r["day"] for r in test)
        cut = (datetime.fromisoformat(start) - timedelta(days=EMBARGO_DAYS)).date().isoformat()
        train = [r for r in prim if r["day"] < cut]
        if len(train) < MIN_TRAIN or len(set(r["y"] for r in train)) < 2:
            continue
        m = ml.model_fit(kind, [ml_tase._vec(r["x"]) for r in train], [r["y"] for r in train])
        thr = median(oos_scores) if oos_scores else median(ml.model_predict(m, ml_tase._vec(r["x"])) for r in train)
        sc = [ml.model_predict(m, ml_tase._vec(r["x"])) for r in test]
        kept = [r for r, p in zip(test, sc) if p >= thr]
        oos_scores += sc
        n_all += len(test)
        kept_all += kept
        a = mean(r["res"] for r in test)
        k = mean(r["res"] for r in kept) if kept else a
        diffs.append(k - a)
        per_q.append(dict(q=q, n=len(test), kept=len(kept), all_avg=round(a, 3), kept_avg=round(k, 3),
                          thr=round(thr, 3)))
    rnd = random.Random(11)
    bs = sorted(mean(rnd.choice(diffs) for _ in diffs) for _ in range(BOOT)) if diffs else [0]
    p = sum(b <= 0 for b in bs) / len(bs)
    scored = [r for r in prim if any(quarter(r["day"]) == x["q"] for x in per_q)]
    prim_avg = mean(r["res"] for r in scored) if scored else None
    kept_avg = mean(r["res"] for r in kept_all) if kept_all else None
    share = len(kept_all) / n_all if n_all else 0
    p_bonf = min(1.0, p * K)
    helps = bool(p_bonf < 0.05 and kept_avg is not None and prim_avg is not None and kept_avg > prim_avg and share >= 0.3)
    return dict(kind=kind, quarters=len(per_q), n_primary=n_all, n_kept=len(kept_all), keep_share=round(share, 3),
                primary_avg=round(prim_avg, 4) if prim_avg is not None else None,
                kept_avg=round(kept_avg, 4) if kept_avg is not None else None,
                mean_quarter_gain=round(mean(diffs), 4) if diffs else None,
                ci90=[round(bs[int(0.05 * len(bs))], 4), round(bs[int(0.95 * len(bs))], 4)],
                quarters_better=sum(d > 0 for d in diffs), p=round(p, 4), p_bonf=round(p_bonf, 4),
                verdict="helps" if helps else "does_not_help", per_quarter=per_q)


def main():
    D = ml_tase.fetch(YahooProvider(), datetime.now(timezone.utc).date())
    prim = build(D)
    doc = dict(run=datetime.now(timezone.utc).isoformat(), n_primary_total=len(prim),
               primary_avg_total=round(mean(r["res"] for r in prim), 4) if prim else None,
               variants=[run(prim, k) for k in ("logit", "gbm")])
    os.makedirs("out", exist_ok=True)
    with open("out/meta_tase.json", "w") as fh:
        json.dump(doc, fh, indent=1)
    print("RESULT_JSON " + json.dumps(doc))


if __name__ == "__main__":
    main()
