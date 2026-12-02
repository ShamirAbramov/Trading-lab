"""Free AI layers for the market as a whole.

1. Market-regime clustering (k-means, unsupervised): every day of S&P 500 history is described by
   trend and volatility; similar days are grouped into 4 "market moods". For each mood we measure,
   from out-of-sample research trades, which strategies actually worked there.
2. Anomaly detection: robust statistics flag stocks whose move or volume today is far outside
   their own recent behaviour and their sector's move (possible news / institutional activity).
"""
from __future__ import annotations

import math
import random
import statistics
from bisect import bisect_right
from typing import Dict, List, Optional, Sequence

RFEAT = ["ret20", "vol20", "d_sma50", "d_sma200"]


def _day_feats(closes: Sequence[float], i: int) -> Optional[List[float]]:
    if i < 200:
        return None
    c = closes[i - 200:i + 1]
    rets = [c[k] / c[k - 1] - 1 for k in range(len(c) - 20, len(c))]
    return [100 * (c[-1] / c[-21] - 1), 100 * statistics.pstdev(rets) * math.sqrt(252),
            100 * (c[-1] / statistics.fmean(c[-50:]) - 1), 100 * (c[-1] / statistics.fmean(c) - 1)]


def kmeans(X: List[List[float]], k: int = 4, iters: int = 60, seed: int = 7):
    rnd = random.Random(seed)
    cents = [list(rnd.choice(X))]
    while len(cents) < k:                                         # k-means++ initialisation
        d2 = [min(sum((a - b) ** 2 for a, b in zip(x, c)) for c in cents) for x in X]
        r, acc = rnd.random() * sum(d2), 0.0
        for x, w in zip(X, d2):
            acc += w
            if acc >= r:
                cents.append(list(x))
                break
    lab = [0] * len(X)
    for _ in range(iters):
        lab = [min(range(k), key=lambda j: sum((a - b) ** 2 for a, b in zip(x, cents[j]))) for x in X]
        for j in range(k):
            m = [x for x, l in zip(X, lab) if l == j]
            if m:
                cents[j] = [statistics.fmean(col) for col in zip(*m)]
    return cents, lab


def _name(c_raw: List[float], vol_med: float) -> str:
    ret20, vol, _, d200 = c_raw
    if d200 < 0 and vol > 40:
        return "פאניקה / קריסה"
    if d200 < 0:
        return "שוק יורד ותנודתי"
    if ret20 <= 1:
        return "מגמה עולה בהפסקה / תיקון"
    return "שוק עולה ורגוע" if vol <= vol_med else "שוק עולה ותנודתי"


def train_regimes(spy_bars: Sequence, trades: List[dict], log=print) -> Optional[dict]:
    closes = [b.close for b in spy_bars]
    rows = [(spy_bars[i].time, f) for i in range(len(closes)) if (f := _day_feats(closes, i))]
    if len(rows) < 300:
        return None
    X = [f for _, f in rows]
    mu = [statistics.fmean(col) for col in zip(*X)]
    sd = [statistics.pstdev(col) or 1.0 for col in zip(*X)]
    Z = [[(a - m) / s for a, m, s in zip(x, mu, sd)] for x in X]
    cents, lab = kmeans(Z, 4)
    raw = [[c * s + m for c, m, s in zip(ct, mu, sd)] for ct in cents]
    vol_med = statistics.median(r[1] for r in raw)
    names = [_name(r, vol_med) for r in raw]
    times = [t for t, _ in rows]
    table: Dict[str, Dict[str, dict]] = {}
    for t in trades:
        if t.get("r_multiple") is None:
            continue
        from datetime import datetime
        i = bisect_right(times, datetime.fromisoformat(t["entry_time"])) - 1
        if i < 0:
            continue
        g = table.setdefault(str(lab[i]), {}).setdefault(t["strategy"], dict(n=0, sum_r=0.0, wins=0))
        g["n"] += 1
        g["sum_r"] += t["r_multiple"]
        g["wins"] += t["r_multiple"] > 0
    for reg in table.values():
        for g in reg.values():
            g["mean_r"] = round(g.pop("sum_r") / g["n"], 3)
            g["win_pct"] = round(100 * g.pop("wins") / g["n"], 1)
    share = {str(j): round(100 * lab.count(j) / len(lab), 1) for j in range(4)}
    log(f"regimes: {dict(zip(names, share.values()))}")
    return dict(features=RFEAT, mu=mu, sd=sd, centroids=cents, names=names,
                centroids_raw=[[round(v, 2) for v in r] for r in raw], share_pct=share, by_regime=table)


def classify(doc: dict, spy_bars: Sequence) -> Optional[dict]:
    closes = [b.close for b in spy_bars]
    f = _day_feats(closes, len(closes) - 1)
    if not doc or not f:
        return None
    z = [(a - m) / s for a, m, s in zip(f, doc["mu"], doc["sd"])]
    j = min(range(len(doc["centroids"])), key=lambda q: sum((a - b) ** 2 for a, b in zip(z, doc["centroids"][q])))
    tab = doc["by_regime"].get(str(j), {})
    ranked = sorted(([k, v] for k, v in tab.items() if v["n"] >= 30), key=lambda kv: -kv[1]["mean_r"])
    return dict(regime=j, name=doc["names"][j], share_pct=doc["share_pct"].get(str(j)),
                spy=dict(zip(RFEAT, [round(v, 2) for v in f])),
                best=[dict(strategy=k, **v) for k, v in ranked[:3]],
                worst=[dict(strategy=k, **v) for k, v in ranked[-3:][::-1]] if len(ranked) > 3 else [])


# ---------------------------------------------------------------- anomalies
def anomalies(daily: Dict[str, object], sector_of, top: int = 10) -> List[dict]:
    rows, sec_moves = [], {}
    for sym, s in daily.items():
        b = getattr(s, "bars", None) or []
        if len(b) < 62:
            continue
        c = [x.close for x in b[-62:]]
        rets = [c[k] / c[k - 1] - 1 for k in range(1, len(c))]
        hist, today = rets[:-1], rets[-1]
        med = statistics.median(hist)
        mad = statistics.median(abs(r - med) for r in hist) * 1.4826 or 1e-9      # robust stdev
        lv = [math.log(x.volume + 1) for x in b[-61:]]
        vmu, vsd = statistics.fmean(lv[:-1]), statistics.pstdev(lv[:-1]) or 1e-9
        r = dict(symbol=sym, sector=sector_of(sym), ret_pct=round(100 * today, 2), z_move=round((today - med) / mad, 1),
                 z_vol=round((lv[-1] - vmu) / vsd, 1), rvol=round(b[-1].volume / math.exp(vmu), 1))
        rows.append(r)
        sec_moves.setdefault(r["sector"], []).append(today)
    sec_med = {k: statistics.median(v) for k, v in sec_moves.items()}
    out = []
    for r in rows:
        r["vs_sector_pct"] = round(r["ret_pct"] - 100 * sec_med.get(r["sector"], 0.0), 2)
        r["strength"] = round(max(abs(r["z_move"]), 0) + max(r["z_vol"], 0), 1)
        if abs(r["z_move"]) >= 3 or r["z_vol"] >= 3:
            r["why"] = ("תנועה חריגה" if abs(r["z_move"]) >= 3 else "") + \
                       (" + " if abs(r["z_move"]) >= 3 and r["z_vol"] >= 3 else "") + ("נפח חריג" if r["z_vol"] >= 3 else "")
            out.append(r)
    out.sort(key=lambda r: -r["strength"])
    return out[:top]
