"""Issue #4 follow-up (ChatGPT review): sensitivity of the block bootstrap to block length and to the number of
independent blocks, and its actual coverage.

Part A (real data): the legacy day report's trades, CI for block = trade, day, week, 2 weeks, 4 weeks.
Part B (SYNTHETIC data, labeled): Monte Carlo coverage. True mean R is 0; trades inside a week share a common
week shock (rho = share of variance from the week). For K weeks we count how often the 90% CI contains 0 and how
often the family-wise lower bound (n_tests=12) is > 0 (a false "positive"), for iid vs week-block.

    python -m experiments.evidence_sensitivity lab/reports/day-latest/trades.csv
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime

from tradinglab.backtest.metrics import cluster_bootstrap
from tradinglab.core import calendar as cal


def ci(groups, alpha=0.10, n_tests=12, iters=1000):
    d = cluster_bootstrap(groups, iters=iters)
    it = len(d)
    return d[int(it * alpha / 2)], d[int(it * (1 - alpha / 2)) - 1], d[max(0, int(it * alpha / 2 / n_tests))]


def part_a(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("r_multiple")]
    rs = [float(r["r_multiple"]) for r in rows]
    days = [cal.to_et(datetime.fromisoformat(r["entry_time"])).date() for r in rows]
    d0 = min(days)
    keys = dict(trade=list(range(len(rs))), day=days,
                week=[tuple(d.isocalendar()[:2]) for d in days],
                week2=[(d - d0).days // 14 for d in days], week4=[(d - d0).days // 28 for d in days])
    out = {}
    for k, ks in keys.items():
        by = defaultdict(list)
        for r, key in zip(rs, ks):
            by[key].append(r)
        lo, hi, adj = ci(list(by.values()), iters=4000)
        out[k] = dict(blocks=len(by), ci=[round(lo, 4), round(hi, 4)], width=round(hi - lo, 4), ci_low_adj_12=round(adj, 4))
    return dict(n=len(rs), mean_r=round(sum(rs) / len(rs), 4), by_block=out)


def part_b(weeks_list=(5, 10, 20, 40), per_week=24, rho=0.3, sims=300, seed=7):
    rng = random.Random(seed)
    res = {}
    for K in weeks_list:
        cov = dict(iid=0, week=0)
        fp = dict(iid=0, week=0)
        for _ in range(sims):
            groups = []
            for _w in range(K):
                shock = rng.gauss(0, rho ** 0.5)
                groups.append([shock + rng.gauss(0, (1 - rho) ** 0.5) for _ in range(per_week)])
            flat = [[x] for g in groups for x in g]
            for name, gs in (("iid", flat), ("week", groups)):
                lo, hi, adj = ci(gs, iters=400)
                cov[name] += lo <= 0 <= hi
                fp[name] += adj > 0
        res[K] = dict(trades=K * per_week, coverage_90=dict((k, round(v / sims, 3)) for k, v in cov.items()),
                      false_positive_adj12=dict((k, round(v / sims, 3)) for k, v in fp.items()))
    return dict(synthetic=True, rho=rho, per_week=per_week, sims=sims, by_weeks=res)


if __name__ == "__main__":
    a = part_a(sys.argv[1])
    print("SENS_A " + json.dumps(a))
    b = part_b()
    print("SENS_B " + json.dumps(b))
