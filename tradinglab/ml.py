"""AI layer: a meta-labeling model that estimates the probability a signal ends in profit.

How it is built (weekly, inside the research job):
  * every out-of-sample research trade becomes one example: features measured on the SIGNAL bar
    (the bar before entry — nothing from the future), label = the trade ended with R > 0;
  * features: momentum, trend distance, volatility, relative volume, range position, gap, RSI,
    market context (SPY trend), and which strategy fired;
  * model: L2-regularised logistic regression (pure Python, no paid service);
  * honest test: trained on the earliest 70% of trades (by time), scored on the latest 30% it never saw.
    The model is marked ACTIVE only if it clearly improves results there (AUC and the mean R of the
    signals it ranks in the top half). Otherwise it is published for transparency but changes nothing.
"""
from __future__ import annotations

import bisect
import math
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from .core.io import read_json, write_json

FEATURES = ["ret1", "ret5", "ret20", "ret63", "d_sma20", "d_sma50", "d_sma200", "rsi14", "atr_pct", "rvol",
            "range_pos", "d_hi252", "gap", "bar_pos", "spy_ret20", "spy_trend"]
MIN_TEST = 150


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def features(bars: Sequence, i: int, spy: Optional["_SpyIndex"] = None) -> Optional[Dict[str, float]]:
    """Features of bars[i] using bars[:i+1] only (no look-ahead). None when history is too short."""
    if i < 25:
        return None
    c = [b.close for b in bars[max(0, i - 260):i + 1]]
    hi = [b.high for b in bars[max(0, i - 260):i + 1]]
    lo = [b.low for b in bars[max(0, i - 260):i + 1]]
    v = [b.volume for b in bars[max(0, i - 21):i + 1]]
    last, b = c[-1], bars[i]

    def ret(n):
        return 100 * (last / c[-1 - n] - 1) if len(c) > n and c[-1 - n] > 0 else 0.0

    def dsma(n):
        n = min(n, len(c))
        m = _mean(c[-n:])
        return 100 * (last / m - 1) if m > 0 else 0.0
    gains = [max(0.0, c[k] - c[k - 1]) for k in range(len(c) - 14, len(c))]
    losses = [max(0.0, c[k - 1] - c[k]) for k in range(len(c) - 14, len(c))]
    ag, al = _mean(gains), _mean(losses)
    rsi = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    trs = [max(hi[k] - lo[k], abs(hi[k] - c[k - 1]), abs(lo[k] - c[k - 1])) for k in range(len(c) - 14, len(c))]
    h20, l20 = max(hi[-20:]), min(lo[-20:])
    av = _mean(v[:-1])
    f = dict(ret1=ret(1), ret5=ret(5), ret20=ret(20), ret63=ret(63), d_sma20=dsma(20), d_sma50=dsma(50),
             d_sma200=dsma(200), rsi14=rsi, atr_pct=100 * _mean(trs) / last if last else 0.0,
             rvol=min(10.0, v[-1] / av) if av > 0 else 1.0,
             range_pos=(last - l20) / (h20 - l20) if h20 > l20 else 0.5,
             d_hi252=100 * (last / max(hi) - 1) if max(hi) > 0 else 0.0,
             gap=100 * (b.open / c[-2] - 1) if c[-2] > 0 else 0.0,
             bar_pos=(b.close - b.low) / (b.high - b.low) if b.high > b.low else 0.5,
             spy_ret20=0.0, spy_trend=0.0)
    if spy:
        j, sb = spy.at(b.time), spy.bars
        if j >= 20:
            sc = [x.close for x in sb[max(0, j - 200):j + 1]]
            f["spy_ret20"] = 100 * (sc[-1] / sc[-21] - 1)
            f["spy_trend"] = 1.0 if sc[-1] > _mean(sc) else -1.0
    return f


class _SpyIndex:
    def __init__(self, bars):
        self.bars, self.times = bars, [b.time for b in bars]

    def at(self, t):
        return bisect.bisect_right(self.times, t) - 1


def _vector(f: Dict[str, float], strat: str, strategies: List[str]) -> List[float]:
    return [float(f[k]) for k in FEATURES] + [1.0 if strat == s else 0.0 for s in strategies]


def _sigmoid(z):
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def fit(X: List[List[float]], y: List[int], l2: float = 1.0, epochs: int = 250, lr: float = 0.3):
    n, d = len(X), len(X[0])
    mu = [_mean([r[k] for r in X]) for k in range(d)]
    sd = [math.sqrt(_mean([(r[k] - mu[k]) ** 2 for r in X])) or 1.0 for k in range(d)]
    Z = [[(r[k] - mu[k]) / sd[k] for k in range(d)] for r in X]
    w, b0 = [0.0] * d, math.log((sum(y) + 1) / (n - sum(y) + 1))
    for _ in range(epochs):                                   # full-batch gradient descent
        g, gb = [0.0] * d, 0.0
        for z, t in zip(Z, y):
            e = _sigmoid(b0 + sum(wk * zk for wk, zk in zip(w, z))) - t
            gb += e
            for k in range(d):
                g[k] += e * z[k]
        b0 -= lr * gb / n
        for k in range(d):
            w[k] -= lr * (g[k] / n + l2 * w[k] / n)
    return dict(mu=mu, sd=sd, w=w, b=b0)


def predict(m: dict, x: List[float]) -> float:
    z = [(xk - mu) / sd for xk, mu, sd in zip(x, m["mu"], m["sd"])]
    return _sigmoid(m["b"] + sum(wk * zk for wk, zk in zip(m["w"], z)))


def auc(p: List[float], y: List[int]) -> Optional[float]:
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(p)), key=lambda k: p[k])
    rank_sum, k = 0.0, 0
    while k < len(order):                                     # average ranks for ties
        j = k
        while j + 1 < len(order) and p[order[j + 1]] == p[order[k]]:
            j += 1
        r = (k + j) / 2 + 1
        for q in range(k, j + 1):
            if y[order[q]]:
                rank_sum += r
        k = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def build_examples(trades: List[dict], series: Dict[str, object], spy=None):
    """One example per trade: features on the bar before the entry bar."""
    spy_idx = _SpyIndex(spy.bars) if spy is not None and getattr(spy, "bars", None) else None
    times = {s: [b.time for b in ser.bars] for s, ser in series.items()}
    out = []
    for t in trades:
        ser = series.get(t["symbol"])
        if ser is None or t.get("r_multiple") is None:
            continue
        et = datetime.fromisoformat(t["entry_time"])
        i = bisect.bisect_left(times[t["symbol"]], et) - 1     # signal bar = last bar strictly before entry
        if i < 0:
            continue
        f = features(ser.bars, i, spy_idx)
        if f:
            out.append((et, t["strategy"], f, 1 if t["r_multiple"] > 0 else 0, t["r_multiple"]))
    out.sort(key=lambda e: e[0])
    return out


def train(trades: List[dict], series: Dict[str, object], mode: str, spy=None, max_rows: int = 20000,
          log=print) -> dict:
    ex = build_examples(trades, series, spy)[-max_rows:]
    strategies = sorted({e[1] for e in ex})
    res = dict(mode=mode, created=datetime.now().isoformat(timespec="seconds"), n=len(ex), active=False,
               features=FEATURES, strategies=strategies, model=None)
    if len(ex) < 3 * MIN_TEST:
        res["reason"] = f"מעט מדי דוגמאות ({len(ex)})"
        return res
    cut = int(len(ex) * 0.7)
    tr, te = ex[:cut], ex[cut:]
    m = fit([_vector(e[2], e[1], strategies) for e in tr], [e[3] for e in tr])
    p = [predict(m, _vector(e[2], e[1], strategies)) for e in te]
    y = [e[3] for e in te]
    rs = [e[4] for e in te]
    order = sorted(range(len(te)), key=lambda k: -p[k])
    top = [rs[k] for k in order[:len(order) // 2]]
    bot = [rs[k] for k in order[len(order) // 2:]]
    pk = knn_probs(tr, te)                                   # second model: similar past situations
    pe = [(x + z) / 2 for x, z in zip(p, pk)]                  # ensemble of both
    sub = {}
    for name, pp in (("logistic", p), ("knn", pk), ("ensemble", pe)):
        o = sorted(range(len(te)), key=lambda k: -pp[k])
        aa = auc(pp, y)
        sub[name] = dict(auc=None if aa is None else round(aa, 3),
                         top_half_mean_r=round(_mean([rs[k] for k in o[:len(o) // 2]]), 3))
    res["models"] = sub
    p = pe
    order = sorted(range(len(te)), key=lambda k: -p[k])
    top = [rs[k] for k in order[:len(order) // 2]]
    bot = [rs[k] for k in order[len(order) // 2:]]
    a = auc(p, y)
    test = dict(n=len(te), from_=te[0][0].isoformat(), auc=None if a is None else round(a, 3),
                base_win_pct=round(100 * _mean(y), 1), base_mean_r=round(_mean(rs), 3),
                top_half_mean_r=round(_mean(top), 3), bottom_half_mean_r=round(_mean(bot), 3),
                top_half_win_pct=round(100 * _mean([1 if r > 0 else 0 for r in top]), 1))
    res["test"] = test
    # Active only if it ranks better than chance AND the signals it prefers actually make money:
    # re-ranking a family of losing signals (top half still < 0 R) must not promote them as "AI-approved".
    res["active"] = bool(a is not None and a >= 0.53 and len(te) >= MIN_TEST
                         and test["top_half_mean_r"] > test["base_mean_r"] + 0.03
                         and test["top_half_mean_r"] > 0)
    res["reason"] = ("שיפר את התוצאות על נתונים שלא ראה — פעיל" if res["active"]
                     else "לא הוכיח שיפור על נתונים שלא ראה — מוצג בלבד, לא משפיע")
    full = fit([_vector(e[2], e[1], strategies) for e in ex], [e[3] for e in ex])
    res["model"] = full
    res["examples"] = [[e[1], round(e[4], 3)] + [round(e[2][k], 3) for k in FEATURES] for e in ex[-12000:]]
    res["base_rate"] = round(_mean([e[3] for e in ex]), 4)
    imp = sorted(zip(FEATURES, full["w"][:len(FEATURES)]), key=lambda kv: -abs(kv[1]))
    res["top_features"] = [(k, round(w, 3)) for k, w in imp[:6]]
    log(f"AI {mode}: n={len(ex)} test AUC={test['auc']} meanR all={test['base_mean_r']} "
        f"top-half={test['top_half_mean_r']} → {'ACTIVE' if res['active'] else 'shadow'}")
    return res


K = 40


def _z(f, mu, sd):
    return [(f[k] - mu[i]) / sd[i] for i, k in enumerate(FEATURES)]


def knn_probs(train, test, k: int = K, cap: int = 1200):
    """Win rate of the k most similar past signals of the same strategy (features standardised on train)."""
    d = len(FEATURES)
    mu = [_mean([e[2][f] for e in train]) for f in FEATURES]
    sd = [math.sqrt(_mean([(e[2][f] - mu[i]) ** 2 for e in train])) or 1.0 for i, f in enumerate(FEATURES)]
    by: Dict[str, list] = {}
    for e in train:
        by.setdefault(e[1], []).append((_z(e[2], mu, sd), e[3]))
    base = _mean([e[3] for e in train])
    out = []
    for e in test:
        pool = by.get(e[1], [])[-cap:]
        if len(pool) < k:
            out.append(base)
            continue
        q = _z(e[2], mu, sd)
        dist = sorted(((sum((a - b) ** 2 for a, b in zip(q, z)), y) for z, y in pool), key=lambda t: t[0])[:k]
        out.append((sum(y for _, y in dist) + base * 2) / (k + 2))      # light shrink toward the base rate
    return out


def analogs(doc: dict, f: Dict[str, float], strategy: str, k: int = K) -> Optional[dict]:
    """The k most similar past signals of this strategy and how they ended."""
    ex = [e for e in (doc.get("examples") or []) if e[0] == strategy]
    m = doc.get("model")
    if len(ex) < k or not m:
        return None
    mu, sd = m["mu"][:len(FEATURES)], m["sd"][:len(FEATURES)]
    q = _z(f, mu, sd)
    near = sorted(ex, key=lambda e: sum((a - (b - mu[i]) / sd[i]) ** 2 for i, (a, b) in enumerate(zip(q, e[2:]))))[:k]
    rs = [e[1] for e in near]
    return dict(n=k, win_pct=round(100 * sum(1 for r in rs if r > 0) / k, 1), mean_r=round(_mean(rs), 3))


def path(home: str, mode: str) -> str:
    return os.path.join(home, f"ai_{mode}.json")


def save(res: dict, home: str):
    write_json(path(home, res["mode"]), res, indent=1)


def load(home: str, mode: str) -> Optional[dict]:
    return read_json(path(home, mode), None)


def evaluate(model_doc: Optional[dict], bars: Sequence, strategy: str, spy=None) -> Optional[dict]:
    """AI view of a signal on its last completed bar: probability of profit (ensemble) + similar past cases."""
    if not model_doc or not model_doc.get("model") or not bars:
        return None
    spy_idx = _SpyIndex(spy) if spy else None
    f = features(bars, len(bars) - 1, spy_idx)
    if not f:
        return None
    pl = predict(model_doc["model"], _vector(f, strategy, model_doc["strategies"]))
    an = analogs(model_doc, f, strategy)
    p = (pl + an["win_pct"] / 100) / 2 if an else pl
    return dict(prob=p, analogs=an)


def score(model_doc: Optional[dict], bars: Sequence, strategy: str, spy=None) -> Optional[float]:
    r = evaluate(model_doc, bars, strategy, spy)
    return r["prob"] if r else None


FEATURE_HE = {"ret1": "תשואה יומית", "ret5": "תשואה שבועית", "ret20": "תשואה חודשית", "ret63": "תשואה 3 חודשים",
              "d_sma20": "מרחק מממוצע 20", "d_sma50": "מרחק מממוצע 50", "d_sma200": "מרחק מממוצע 200",
              "rsi14": "RSI", "atr_pct": "תנודתיות", "rvol": "נפח יחסי", "range_pos": "מיקום בטווח 20",
              "d_hi252": "מרחק משיא שנתי", "gap": "גאפ פתיחה", "bar_pos": "סגירה בתוך הנר",
              "spy_ret20": "מגמת השוק בחודש", "spy_trend": "השוק מעל/מתחת לממוצע"}


# ---------------------------------------------------------------- gradient-boosted stumps (non-linear, pure Python)
def gbm_fit(X: List[List[float]], y: List[int], rounds: int = 150, lr: float = 0.05, bins: int = 16,
            min_leaf: int = 30, l2: float = 1.0) -> dict:
    """Logistic-loss gradient boosting with one-split trees on quantile bins. Catches thresholds and bends a straight
    line misses (e.g. 'a gap is only good up to ~3x the stock's normal noise'). Small, slow learning rate = cautious."""
    n, d = len(X), len(X[0])
    cuts = []
    for k in range(d):
        col = sorted(r[k] for r in X)
        cs = sorted({col[int(n * q / bins)] for q in range(1, bins)})
        cuts.append(cs)
    B = [[bisect.bisect_right(cuts[k], r[k]) for k in range(d)] for r in X]
    p0 = (sum(y) + 1) / (n + 2)
    base = math.log(p0 / (1 - p0))
    F = [base] * n
    trees = []
    for _ in range(rounds):
        g = [_sigmoid(f) - t for f, t in zip(F, y)]          # gradient
        h = [max(1e-6, (_sigmoid(f)) * (1 - _sigmoid(f))) for f in F]
        G, H = sum(g), sum(h)
        best = None
        for k in range(d):
            nb = len(cuts[k]) + 1
            gs, hs, cs = [0.0] * nb, [0.0] * nb, [0] * nb
            for i in range(n):
                b = B[i][k]
                gs[b] += g[i]
                hs[b] += h[i]
                cs[b] += 1
            gl = hl = 0.0
            cl = 0
            for b in range(nb - 1):
                gl += gs[b]
                hl += hs[b]
                cl += cs[b]
                if cl < min_leaf or n - cl < min_leaf:
                    continue
                gr, hr = G - gl, H - hl
                gain = gl * gl / (hl + l2) + gr * gr / (hr + l2) - G * G / (H + l2)
                if best is None or gain > best[0]:
                    best = (gain, k, b, -gl / (hl + l2), -gr / (hr + l2))
        if best is None:
            break
        _, k, b, wl, wr = best
        thr = cuts[k][b]
        trees.append((k, thr, lr * wl, lr * wr))
        for i in range(n):
            F[i] += lr * (wl if B[i][k] <= b else wr)
    return dict(kind="gbm", base=base, trees=trees)


def gbm_predict(m: dict, x: List[float]) -> float:
    f = m["base"]
    for k, thr, wl, wr in m["trees"]:
        f += wl if x[k] <= thr else wr
    return _sigmoid(f)


def model_fit(kind: str, X, y):
    return gbm_fit(X, y) if kind == "gbm" else dict(fit(X, y, l2=2.0, epochs=200), kind="logit")


def model_predict(m: dict, x) -> float:
    return gbm_predict(m, x) if m.get("kind") == "gbm" else predict(m, x)
