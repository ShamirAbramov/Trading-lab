"""Issue #4 / R6 follow-up (ChatGPT review 15.12): family-wise false positives of the week-block bootstrap.

SYNTHETIC data only. Each simulation has 12 null candidates (true mean R = 0). We count how often AT LEAST ONE
of the 12 gets a Bonferroni-adjusted lower bound > 0 (the 'positive' test of metrics.evidence with n_tests=12),
with 400 vs 20,000 bootstrap draws, several seeds, and two correlation setups:
  shared       all 12 candidates feel the same week shock (strategies traded on the same market)
  independent  each candidate has its own week shocks
Monte Carlo standard error is reported for every rate. numpy is used only for speed; the estimator is the same
ratio estimator as metrics.cluster_bootstrap (sum of R / number of trades over resampled weeks).

    python -m experiments.evidence_familywise
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

ALPHA, N_TESTS = 0.10, 12


def adj_lower(sums, cnts, draws, rng):
    k = len(sums)
    idx = rng.integers(0, k, size=(draws, k))
    dist = np.sort(sums[idx].sum(1) / cnts[idx].sum(1))
    return dist[max(0, int(draws * ALPHA / 2 / N_TESTS))]


def run(weeks, per_week=24, rho=0.3, sims=200, draws=400, setup="shared", seed=1):
    rng = np.random.default_rng(seed)
    any_fp = 0
    single_fp = 0
    for _ in range(sims):
        common = rng.normal(0, math.sqrt(rho), weeks)
        hit = False
        for c in range(N_TESTS):
            shock = common if setup == "shared" else rng.normal(0, math.sqrt(rho), weeks)
            x = shock[:, None] + rng.normal(0, math.sqrt(1 - rho), (weeks, per_week))
            lo = adj_lower(x.sum(1), np.full(weeks, per_week, float), draws, rng)
            if lo > 0:
                hit = True
                if c == 0:
                    single_fp += 1
        any_fp += hit
    p, q = any_fp / sims, single_fp / sims
    se = lambda r: round(math.sqrt(max(r * (1 - r), 1e-9) / sims), 4)
    return dict(weeks=weeks, setup=setup, draws=draws, seed=seed, sims=sims, tail_index=max(0, int(draws * ALPHA / 2 / N_TESTS)),
                familywise_fp=round(p, 4), familywise_se=se(p), single_fp=round(q, 4), single_se=se(q))


if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for weeks in (10, 20, 40):
        for setup in ("shared", "independent"):
            for draws in (400, 20000):
                for seed in (1, 2):
                    t0 = time.time()
                    r = run(weeks, sims=sims, draws=draws, setup=setup, seed=seed)
                    r["sec"] = round(time.time() - t0, 1)
                    print("FW " + json.dumps(r), flush=True)
