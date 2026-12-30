"""Survivorship-free check of the candle learning model with a 5-session hold (30.12 03:30 IL), prompted by
ml_hourly.py variant D (NY +0.78%/trade after 0.15%, but on CURRENT S&P 500 members). PRE-REGISTERED before running.
Data: Dot's point-in-time S&P 500 package (private; path in SP_DIR, never committed): daily OHLCV 2016-2026 and the
member-day crosswalk; a stock is a candidate on day t only if it was a member that day (executable_candidate).
Decision at the close of day t, every 5th session (non-overlapping), from 2018-01; entry = open of t+1, exit = close
of t+5. Universe: members with median 10-day dollar turnover >= $20M. Features: the last 12 daily candles (close vs
now, body, upper/lower wick, volume vs 20-day median), slopes over 3/6/12 sessions, 5- and 20-day return, 20-day
volatility, distance from the 20-day high, SPY 5-day return, rank of the 5-day return that day. Label: the 5-session
return > cost. Model: HistGradientBoostingClassifier (200, 0.05, depth 3, leaf 100), refit every 12 decisions on
decisions whose exit is before the current decision. Book: top 5 vs 200 random draws of 5; minus beta x SPY (beta from
60 prior daily returns). Costs 0.05% and 0.15% round trip. Pass: positive after 0.15% in both halves AND hedged >
random hedged AND share of random >= model < 5%."""
import json
import os
import random
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

D = os.environ.get("SP_DIR", "/tmp/sp/x")
px = pd.read_parquet(os.path.join(D, "daily_ohlc.parquet"), columns=["symbol", "date", "open", "high", "low", "close", "volume"])
cw = pd.read_parquet(os.path.join(D, "member_day_crosswalk.parquet"), columns=["symbol", "date", "executable_candidate"])
mem = set(map(tuple, cw[cw.executable_candidate][["symbol", "date"]].itertuples(index=False)))
px = px.sort_values(["symbol", "date"])
dates = sorted(px.date.unique())
pos = {d: i for i, d in enumerate(dates)}
spy = px[px.symbol == "SPY"].set_index("date")["close"]
dec = [d for k, d in enumerate(dates) if d >= pd.Timestamp("2016-03-01") and k % 5 == 0 and k + 5 < len(dates)]
dec_set = set(dec)
rows = []
for s, g in px.groupby("symbol"):
    if s == "SPY":
        continue
    g = g.reset_index(drop=True)
    o, h, l, c, v, dt = (g[x].values for x in ("open", "high", "low", "close", "volume", "date"))
    sr = spy.reindex(g.date).values
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1]
    sret = np.r_[np.nan, sr[1:] / sr[:-1] - 1]
    for i in range(60, len(g) - 5):
        d = dt[i]
        if d not in dec_set or (s, d) not in mem:
            continue
        if pos.get(dt[i + 5]) != pos[d] + 5:       # gaps in the symbol's history: skip
            continue
        turn = c[i - 9:i + 1] * v[i - 9:i + 1]
        if np.median(turn) < 20e6:
            continue
        lc = c[i]
        vmed = np.median(v[i - 19:i + 1]) or 1.0
        f = dict(r5=lc / c[i - 5] - 1, r20=lc / c[i - 20] - 1, vol20=float(np.nanstd(ret[i - 19:i + 1])),
                 off_hi20=lc / h[i - 19:i + 1].max() - 1, spy5=sr[i] / sr[i - 5] - 1)
        for q, j in enumerate(range(i - 11, i + 1)):
            rg = (h[j] - l[j]) or 1e-9
            f[f"c{q}_ret"] = c[j] / lc - 1
            f[f"c{q}_body"] = (c[j] - o[j]) / lc
            f[f"c{q}_up"] = (h[j] - max(o[j], c[j])) / rg
            f[f"c{q}_lo"] = (min(o[j], c[j]) - l[j]) / rg
            f[f"c{q}_v"] = v[j] / vmed
        for w in (3, 6, 12):
            y = c[i - w + 1:i + 1] / lc
            f[f"slope{w}"] = float(np.polyfit(np.arange(w), y, 1)[0])
        x, y_ = sret[i - 59:i + 1], ret[i - 59:i + 1]
        ok = ~(np.isnan(x) | np.isnan(y_))
        b = float(np.cov(x[ok], y_[ok])[0, 1] / np.var(x[ok])) if ok.sum() > 30 and np.var(x[ok]) > 0 else 1.0
        r = 100 * (c[i + 5] / o[i + 1] - 1)
        sm = 100 * (sr[i + 5] / spy.get(dt[i + 1], np.nan) - 1) if dt[i + 1] in spy.index else 0.0
        so = px_open = None
        rows.append(dict(d=d, s=s, f=f, ret=r, beta=b, spy_ret=sm))
print("ROWS", len(rows), "DECISIONS", len({r["d"] for r in rows}), flush=True)
# SPY open-to-close over the same window for hedging
spy_o = px[px.symbol == "SPY"].set_index("date")["open"]
for r in rows:
    k = pos[r["d"]]
    r["spy_ret"] = 100 * (spy[dates[k + 5]] / spy_o[dates[k + 1]] - 1)
grp = defaultdict(list)
for r in rows:
    grp[r["d"]].append(r)
for g in grp.values():
    o_ = sorted(g, key=lambda r: r["f"]["r5"])
    for k, r in enumerate(o_):
        r["f"]["rank5"] = k / max(1, len(o_) - 1)
NAMES = sorted(rows[0]["f"])
DEC = sorted(grp)
X = lambda rs: np.nan_to_num(np.array([[r["f"][n] for n in NAMES] for r in rs]))
res = {}
for cost in (0.05, 0.15):
    picks, model, last = {}, None, -99
    for k, d in enumerate(DEC):
        if d < pd.Timestamp("2018-01-01"):
            continue
        if model is None or k - last >= 12:
            tr = [r for r in rows if pos[r["d"]] + 5 < pos[d]]
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=100,
                                                   random_state=0).fit(X(tr), np.array([int(r["ret"] > cost) for r in tr]))
            last = k
        g = grp[d]
        if len(g) < 20:
            continue
        p = model.predict_proba(X(g))[:, 1]
        picks[d] = [g[j] for j in np.argsort(-p)[:5]]
    ks = sorted(picks)
    h = len(ks) // 2
    m = lambda keys, fn: float(np.mean([fn(r) for kk in keys for r in picks[kk]]))
    raw = lambda r: r["ret"] - cost
    hed = lambda r: r["ret"] - r["beta"] * r["spy_ret"] - cost
    rng = random.Random(0)
    rnd, rnd_h = [], []
    for _ in range(200):
        smp = [r for kk in ks for r in rng.sample(grp[kk], 5)]
        rnd.append(float(np.mean([raw(r) for r in smp])))
        rnd_h.append(float(np.mean([hed(r) for r in smp])))
    mm = m(ks, raw)
    yr = defaultdict(list)
    for kk in ks:
        yr[pd.Timestamp(kk).year] += [raw(r) for r in picks[kk]]
    eq = peak = dd = 0.0
    for kk in ks:
        eq += float(np.mean([raw(r) for r in picks[kk]]))
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    res[cost] = dict(decisions=len(ks), per_trade=round(mm, 3), first_half=round(m(ks[:h], raw), 3),
                     second_half=round(m(ks[h:], raw), 3), random=round(float(np.mean(rnd)), 3),
                     share_random_ge=round(float(np.mean(np.array(rnd) >= mm)), 3), hedged=round(m(ks, hed), 3),
                     random_hedged=round(float(np.mean(rnd_h)), 3), mean_beta=round(m(ks, lambda r: r["beta"]), 2),
                     by_year={str(y): round(float(np.mean(v)), 3) for y, v in sorted(yr.items())},
                     book_dd_pct_points=round(dd, 2))
    print("RES", cost, json.dumps(res[cost]), flush=True)
