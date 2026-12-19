"""Shared pieces for the AI daily tests (top-500 universe): data, panel, labels, walk-forward scores, V3 trades.
Imports experiments/ai_daily_edge.py with UNIVERSE_TOP=500 so every rule is the one already tested."""
import os
import sys

os.environ.setdefault("UNIVERSE_TOP", "500")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FEATS = ["r5", "r20", "r60", "r120", "mom12_1", "vol20", "vol60", "dist_hi", "ldv", "vratio", "rev"]


def build():
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = E.spy_closes(C.index, C)
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    f, elig = E.features(C, R, V)
    dates = C.index
    wk = pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max()
    fridays = [pd.Timestamp(t) for t in sorted(wk.values) if pd.Timestamp(t).year >= 2017 and t != dates[-1]]
    pos = {t: i for i, t in enumerate(dates)}
    P = E.panel(f, elig, fridays)
    del f
    h = 20
    ys = []
    for t, g in P.groupby("date"):
        i = pos[t]
        if i + 1 + h >= len(dates):
            ys.append(pd.Series(np.nan, index=g.index))
            continue
        r = E.fwd(C, i, h).reindex(g["symbol"].values).values
        med = np.nanmedian(r) if np.isfinite(r).any() else np.nan
        ys.append(pd.Series(np.where(np.isnan(r), np.nan, (r > med).astype(float)), index=g.index))
    P["y20"] = pd.concat(ys).reindex(P.index)
    return C, spy, dates, fridays, pos, P


def walk_forward(P, dates, h=20, first=2019):
    from sklearn.ensemble import HistGradientBoostingClassifier
    sc = []
    for yr in range(first, 2027):
        jan = pd.Timestamp(f"{yr}-01-01")
        cut_i = max(0, dates.searchsorted(jan) - 5 - h)
        train = P[(P["date"] <= dates[cut_i]) & P["y20"].notna()]
        test = P[(P["date"] >= jan) & (P["date"] < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(train) < 5000 or not len(test):
            continue
        m = HistGradientBoostingClassifier(random_state=0).fit(train[FEATS], train["y20"].astype(int))
        t2 = test[["date", "symbol"]].copy()
        t2["score"] = m.predict_proba(test[FEATS])[:, 1]
        sc.append(t2)
    return pd.concat(sc, ignore_index=True)
