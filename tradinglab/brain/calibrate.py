"""Item 10: probability calibration. A number shown as "chance of profit" must mean that, out of sample.

Metrics: Brier score, log loss, expected calibration error (ECE, 10 equal-count bins) and a reliability table
(average predicted vs observed rate per bin), always next to the base rate (predicting the overall win rate for
everyone). Methods: Platt scaling (a 1-D logistic fit on the logit of the raw probability) and isotonic regression
(pool-adjacent-violators). Both are fitted on EARLIER predictions only and applied to the next block (walk-forward),
so the calibrated numbers are themselves out of sample.

A probability may be shown as a probability only if `verdict(...) == "calibrated"`: at least MIN_TEST out-of-sample
predictions, ECE <= MAX_ECE, and a Brier score better than the base rate. Otherwise the system shows a score or a
rank, never a percentage (owner: "אין להציג אחוזי הצלחה חזויים ללא מודל הסתברות שעבר כיול ובדיקה עצמאית").
"""
from __future__ import annotations

import math
from bisect import bisect_right
from statistics import mean
from typing import Dict, List, Optional, Sequence

MIN_TEST = 100
MAX_ECE = 0.05
EPS = 1e-6


def _clip(p: float) -> float:
    return min(1 - EPS, max(EPS, float(p)))


def brier(p: Sequence[float], y: Sequence[int]) -> float:
    return mean((pi - yi) ** 2 for pi, yi in zip(p, y))


def log_loss(p: Sequence[float], y: Sequence[int]) -> float:
    return -mean(yi * math.log(_clip(pi)) + (1 - yi) * math.log(1 - _clip(pi)) for pi, yi in zip(p, y))


def reliability(p: Sequence[float], y: Sequence[int], bins: int = 10) -> List[dict]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    out = []
    for b in range(bins):
        idx = order[b * len(order) // bins:(b + 1) * len(order) // bins]
        if idx:
            out.append(dict(n=len(idx), predicted=round(mean(p[i] for i in idx), 4), observed=round(mean(y[i] for i in idx), 4)))
    return out


def ece(p: Sequence[float], y: Sequence[int], bins: int = 10) -> float:
    rel = reliability(p, y, bins)
    n = sum(r["n"] for r in rel) or 1
    return sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in rel) / n


def metrics(p: Sequence[float], y: Sequence[int]) -> dict:
    base = mean(y) if y else None
    return dict(n=len(p), brier=round(brier(p, y), 5), log_loss=round(log_loss(p, y), 5), ece=round(ece(p, y), 4),
                base_rate=round(base, 4) if base is not None else None,
                base_brier=round(brier([base] * len(y), y), 5) if y else None,
                mean_predicted=round(mean(p), 4) if p else None)


# ------------------------------------------------------------------ calibrators
def fit_platt(p: Sequence[float], y: Sequence[int], epochs: int = 400, lr: float = 0.5) -> dict:
    z = [math.log(_clip(x) / (1 - _clip(x))) for x in p]
    a, b = 1.0, 0.0
    n = len(z) or 1
    for _ in range(epochs):
        ga = gb = 0.0
        for zi, yi in zip(z, y):
            q = 1 / (1 + math.exp(-(a * zi + b)))
            ga += (q - yi) * zi
            gb += (q - yi)
        a -= lr * ga / n
        b -= lr * gb / n
    return dict(kind="platt", a=a, b=b)


def fit_isotonic(p: Sequence[float], y: Sequence[int]) -> dict:
    """Pool-adjacent-violators: a non-decreasing step function from raw probability to observed rate."""
    pts = sorted(zip(p, y))
    blocks: List[list] = []                                # [sum_y, n, max_x]
    for x, yi in pts:
        blocks.append([float(yi), 1, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, n, mx = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
            blocks[-1][2] = mx
    return dict(kind="isotonic", xs=[b[2] for b in blocks], ys=[b[0] / b[1] for b in blocks])


def apply(cal: Optional[dict], p: float) -> float:
    if not cal:
        return p
    if cal["kind"] == "platt":
        z = math.log(_clip(p) / (1 - _clip(p)))
        return 1 / (1 + math.exp(-(cal["a"] * z + cal["b"])))
    i = bisect_right(cal["xs"], p)
    i = min(i, len(cal["ys"]) - 1)
    return min(1 - EPS, max(EPS, cal["ys"][i]))


def walk_forward(p: Sequence[float], y: Sequence[int], blocks: List[int], kind: str = "platt", min_fit: int = 100) -> dict:
    """p, y in time order; blocks = block id per row (e.g. week index, non-decreasing). For each block, fit the
    calibrator on all EARLIER rows (at least min_fit) and apply it to this block. Returns OOS raw vs calibrated."""
    raw, cal_p, ys = [], [], []
    uniq = sorted(set(blocks))
    for blk in uniq:
        past = [i for i, b in enumerate(blocks) if b < blk]
        now = [i for i, b in enumerate(blocks) if b == blk]
        if len(past) < min_fit:
            continue
        fit = fit_platt if kind == "platt" else fit_isotonic
        c = fit([p[i] for i in past], [y[i] for i in past])
        for i in now:
            raw.append(p[i])
            cal_p.append(apply(c, p[i]))
            ys.append(y[i])
    if not ys:
        return dict(n=0, verdict="not_calibrated", why_he="אין מספיק תחזיות מחוץ למדגם")
    m_raw, m_cal = metrics(raw, ys), metrics(cal_p, ys)
    return dict(kind=kind, n=len(ys), raw=m_raw, calibrated=m_cal, reliability=reliability(cal_p, ys),
                verdict=verdict(m_cal), raw_verdict=verdict(m_raw))


def verdict(m: dict) -> str:
    if m["n"] < MIN_TEST:
        return "too_few"
    if m["ece"] <= MAX_ECE and m["brier"] < m["base_brier"]:
        return "calibrated"
    return "not_calibrated"


def may_show_probability(report: Optional[dict]) -> bool:
    return bool(report) and report.get("verdict") == "calibrated"
