"""R6 extension (ChatGPT review 15.12, collab#1): family-wise error and power of three 'positive' tests, under
harder SYNTHETIC conditions. Same item (R6), not a new task.

Methods (12 candidates, one-sided, family alpha 5%):
  pct   current metrics.evidence: week-block percentile bootstrap, Bonferroni lower bound (alpha/2/12) > 0
  t     cluster-robust t on the ratio estimator (score e_w = S_w - theta*N_w, CR1, df = k-1), Holm on one-sided p
  wild  wild cluster bootstrap-t under H0 (restricted, Rademacher weights), Holm on one-sided p
Scenarios: base (Gaussian, 24 trades every week) | counts (Poisson trade counts, some weeks empty) |
  heavy (Student-t 3 noise and shocks) | ar1 (week shocks AR(1), phi 0.5) | coverage (each candidate trades in a
  random 50-100% of the weeks). Candidates are independent (the bad case found in R6). Power: one candidate gets
  true mean +0.2 R (others 0); power = P(that candidate is declared positive).

    python -m experiments.evidence_familywise2 [sims]
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

N_TESTS, ALPHA = 12, 0.05          # one-sided family level (= alpha/2 of the 90% two-sided interval in metrics)
RHO = 0.3
B_PCT, B_WILD = 2000, 999


def t_sf(t, df):
    """Survival function of Student t, via the regularised incomplete beta (no scipy)."""
    x = df / (df + t * t)
    p = 0.5 * _betai(df / 2, 0.5, x)
    return p if t > 0 else 1 - p


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _cf(a, b, x) / a
    return 1 - math.exp(lbt) * _cf(b, a, 1 - x) / b


def _cf(a, b, x, it=200, eps=3e-12):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def t_stat(S, N):
    k = len(S)
    theta = S.sum() / N.sum()
    e = S - theta * N
    se = math.sqrt((e ** 2).sum() * k / (k - 1)) / N.sum()
    return theta, (theta / se if se > 0 else 0.0)


def holm(ps):
    order = np.argsort(ps)
    rej = np.zeros(len(ps), bool)
    for i, j in enumerate(order):
        if ps[j] <= ALPHA / (len(ps) - i):
            rej[j] = True
        else:
            break
    return rej


def candidate(rng, k, scen, mean):
    noise = (lambda size: rng.standard_t(3, size) / math.sqrt(3)) if scen == "heavy" else (lambda size: rng.normal(0, 1, size))
    shock = noise(k) * math.sqrt(RHO)
    if scen == "ar1":
        for w in range(1, k):
            shock[w] = 0.5 * shock[w - 1] + math.sqrt(1 - 0.25) * shock[w]
    if scen == "counts":
        N = rng.poisson(24, k).astype(float)
        N[rng.random(k) < 0.15] = 0
    else:
        N = np.full(k, 24.0)
    if scen == "coverage":
        N[rng.random(k) > rng.uniform(0.5, 1.0)] = 0
    if (N > 0).sum() < 3:
        N[:3] = 24.0
    S = np.array([(mean + shock[w] + noise(int(n)) * math.sqrt(1 - RHO)).sum() if n else 0.0 for w, n in enumerate(N)])
    keep = N > 0
    return S[keep], N[keep]


def decide(rng, cands):
    pct, pt, pw = [], [], []
    for S, N in cands:
        k = len(S)
        idx = rng.integers(0, k, size=(B_PCT, k))
        dist = np.sort(S[idx].sum(1) / N[idx].sum(1))
        pct.append(dist[max(0, int(B_PCT * ALPHA / N_TESTS))] > 0)
        theta, t = t_stat(S, N)
        pt.append(t_sf(t, k - 1))
        v = rng.choice([-1.0, 1.0], size=(B_WILD, k))
        Sb = S * v                                   # restricted residuals under H0 (theta = 0): e0 = S
        th = Sb.sum(1) / N.sum()
        e = Sb - th[:, None] * N
        se = np.sqrt((e ** 2).sum(1) * k / (k - 1)) / N.sum()
        tb = np.where(se > 0, th / se, 0.0)
        pw.append((np.sum(tb >= t) + 1) / (B_WILD + 1))
    return np.array(pct), holm(np.array(pt)), holm(np.array(pw))


def wilson(x, n, z=1.96):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def run(k, scen, sims, seed=1):
    rng = np.random.default_rng(seed)
    fw = dict(pct=0, t=0, wild=0)
    pw = dict(pct=0, t=0, wild=0)
    for _ in range(sims):
        null = [candidate(rng, k, scen, 0.0) for _ in range(N_TESTS)]
        for m, r in zip(("pct", "t", "wild"), decide(rng, null)):
            fw[m] += bool(r.any())
        alt = [candidate(rng, k, scen, 0.2)] + null[1:]
        for m, r in zip(("pct", "t", "wild"), decide(rng, alt)):
            pw[m] += bool(r[0])
    return dict(weeks=k, scen=scen, sims=sims, seed=seed,
                fwer={m: dict(rate=round(v / sims, 3), ci95=wilson(v, sims)) for m, v in fw.items()},
                power_0_2R={m: dict(rate=round(v / sims, 3), ci95=wilson(v, sims)) for m, v in pw.items()})


if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for k in (10, 20, 40):
        for scen in ("base", "counts", "heavy", "ar1", "coverage"):
            t0 = time.time()
            r = run(k, scen, sims)
            r["sec"] = round(time.time() - t0, 1)
            print("FW2 " + json.dumps(r), flush=True)
