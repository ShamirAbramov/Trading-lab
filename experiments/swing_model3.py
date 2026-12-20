"""Retrain the combined swing system on all 9 methods with the cleaned data (owner 20.12: "תבצע את האימונים הדרושים").

PRE-REGISTERED 2026-12-20 ~01:00 UTC, before the run. Same as swing_system2.py part 2 (9 methods E1-E6, T1, T2, P1;
candidates = any method fired; liquid universe; exit 2.5 x daily volatility stop, 20% trailing, <= 60 days; cost
0.10% per side) with three changes: the swing_confirm.py cleaning (daily moves beyond +-75% masked, trades above
+300% dropped), three model variants, and the 10-position portfolio.
  v2_win : classifier, label net > 0 (the old system, on cleaned data)
  reg    : regressor on net clipped to [-50%, +100%] (big winners count by size)
  big    : classifier, label net >= +10% (the big moves the owner wants)
Walk-forward: train on everything up to 65 trading days before 1 Jan of the test year, test years 2019-2026.
Each week the 20 best scores; baseline = 20 random candidates of the same week. Weekly mean difference, 3-week block
bootstrap, Bonferroni x3. PASS: p_bonf < 0.05, positive difference and positive net in both 2019-2022 and 2023-2026.
Portfolio: at most 10 positions, 10% of equity each, a day's candidates ranked by score; same for random candidates.
Writes out/swing_model3.json; prints SM3_JSON lines.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from swing_system2 import run_trail  # noqa: E402

COST = 0.001
MAXD = 60
OUT = {}
PERIODS = (("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/swing_model3.json", "w"), indent=1)
    print("SM3_JSON " + json.dumps({k: v}), flush=True)


def build():
    """Data, the 9 methods and the candidate table (shared with patterns_model.py)."""
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = E.spy_closes(C.index, C)
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    r0 = C.pct_change(fill_method=None)
    C = C.mask((r0 > 0.75) | (r0 < -0.75))
    dates = C.index
    n = len(dates)
    ret = C.pct_change(fill_method=None)
    vr = V / V.rolling(20, min_periods=15).median()
    U = (R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)
    vol = ret.rolling(20, min_periods=15).std()
    ma50, ma200 = C.rolling(50, min_periods=35).mean(), C.rolling(200, min_periods=150).mean()
    hi252 = C.rolling(252, min_periods=120).max()
    r5, r20 = C / C.shift(5) - 1, C / C.shift(20) - 1
    r126 = (C / C.shift(126) - 1).where(U).rank(axis=1, pct=True)
    fri = set(pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max().values)
    isfri = np.array([t in fri for t in dates])
    up_mkt = (spy > spy.rolling(200, min_periods=150).mean()).values
    breadth = ((C > ma50).where(U).sum(axis=1) / U.sum(axis=1).replace(0, np.nan)).values
    lead = r126 >= 0.8
    rng20 = C.rolling(20).max() - C.rolling(20).min()
    rng60 = C.rolling(60, min_periods=40).max() - C.rolling(60, min_periods=40).min()
    stopP = np.maximum(0.02, 1.5 * vol)
    M = {
        "E1": (C > C.rolling(60, min_periods=40).max().shift(1)) & (vr >= 1.5),
        "E2": (ret >= 0.08) & (vr >= 3),
        "E3": (r5.where(U).rank(axis=1, method="first") <= 20) & isfri[:, None],
        "E4": lead & (rng20.shift(1) <= 0.5 * rng60.shift(1)) & (C.shift(1) >= 0.9 * hi252.shift(1)) & (C > C.rolling(20).max().shift(1)) & (vr >= 1.5),
        "E5": (ret >= 0.05) & (vr >= 4),
        "E6": lead & (C > ma200) & (r5 <= -0.07),
        "T1": C > C.rolling(20).max().shift(1),
        "T2": C > C.rolling(55, min_periods=40).max().shift(1),
        "P1": (C > ma200) & (ma50 > ma200) & (r5 < 0) & ((hi252 / C - 1) >= 5 * stopP),
    }
    anyfire = np.zeros(C.shape, dtype=bool)
    for k in M:
        M[k] = (M[k] & U).fillna(False)
        anyfire |= M[k].values
    Cv, VOLv = C.values, vol.values
    ii, jj = np.where(anyfire)
    keep = ii + 2 < n
    ii, jj = ii[keep], jj[keep]
    X = pd.DataFrame({k: M[k].values[ii, jj].astype(int) for k in M})
    X["n_methods"] = X[list(M)].sum(axis=1)
    X["vr"], X["vol"] = vr.values[ii, jj], VOLv[ii, jj]
    X["r5"], X["r20"], X["r126"] = r5.values[ii, jj], r20.values[ii, jj], r126.values[ii, jj]
    X["d_hi"] = (C / hi252 - 1).values[ii, jj]
    X["d_ma50"] = (C / ma50 - 1).values[ii, jj]
    X["above200"] = (C > ma200).values[ii, jj].astype(int)
    X["up_mkt"], X["breadth"] = up_mkt[ii].astype(int), breadth[ii]
    X["i"], X["j"] = ii, jj
    nets, days = [], []
    for i, j in zip(ii, jj):
        v = VOLv[i, j] if not np.isnan(VOLv[i, j]) else 0.03
        o = run_trail(Cv[i + 1:i + 2 + MAXD, j], max(0.02, 2.5 * v), 0.20)
        nets.append(o[0] - 2 * COST if o else np.nan)
        days.append(o[1] if o else 0)
    X["net"], X["days"] = nets, days
    X = X[X["net"].notna() & (X["net"] <= 3.0)].reset_index(drop=True)
    X["date"] = dates[X["i"].values]
    X["wk"] = dates[X["i"].values].to_period("W")
    X["yr"] = X["date"].dt.year
    emit("candidates", dict(rows=int(len(X)), win_rate=round(float((X["net"] > 0).mean()), 3),
                            big10=round(float((X["net"] >= 0.10).mean()), 3), net=round(float(X["net"].mean()), 4)))
    feats = list(M) + ["n_methods", "vr", "vol", "r5", "r20", "r126", "d_hi", "d_ma50", "above200", "up_mkt", "breadth"]
    arr = dict(vr=vr.values, vol=VOLv, r5=r5.values, r20=r20.values, r126=r126.values, d_hi=(C / hi252 - 1).values,
               d_ma50=(C / ma50 - 1).values, above200=(C > ma200).values.astype(float), up_mkt=up_mkt.astype(float),
               breadth=breadth)
    return dict(X=X, feats=feats, dates=dates, n=n, Cv=Cv, spy=spy, columns=C.columns, arr=arr)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    B = build()
    X, feats, dates, n, Cv, spy = B["X"], B["feats"], B["dates"], B["n"], B["Cv"], B["spy"]
    variants = {
        "v2_win": lambda: HistGradientBoostingClassifier(random_state=0, max_iter=200),
        "reg": lambda: HistGradientBoostingRegressor(random_state=0, max_iter=200),
        "big": lambda: HistGradientBoostingClassifier(random_state=0, max_iter=200),
    }
    label = {"v2_win": lambda s: (s > 0).astype(int), "reg": lambda s: s.clip(-0.5, 1.0), "big": lambda s: (s >= 0.10).astype(int)}
    scored = {}
    for name, mk in variants.items():
        parts = []
        for Y in range(2019, 2027):
            cut = dates[max(0, dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 65)]
            tr, te = X[X["date"] <= cut], X[X["yr"] == Y].copy()
            if len(tr) < 5000 or not len(te):
                continue
            m = mk().fit(tr[feats].fillna(0), label[name](tr["net"]))
            te["score"] = m.predict(te[feats].fillna(0)) if name == "reg" else m.predict_proba(te[feats].fillna(0))[:, 1]
            parts.append(te)
        scored[name] = pd.concat(parts)
    rc = X[X["yr"] >= 2019].sample(frac=1.0, random_state=0)
    rc_w = rc.groupby("wk").head(20)

    def stats(df):
        r = df["net"].values
        return dict(trades=int(len(r)), win_rate=round(float((r > 0).mean()), 3), net_per_trade=round(float(r.mean()), 4),
                    avg_win=round(float(r[r > 0].mean()), 4), avg_loss=round(float(r[r <= 0].mean()), 4),
                    big10=round(float((r >= 0.10).mean()), 3), loss7=round(float((r <= -0.07).mean()), 3))

    def portfolio(cands):
        by_day = {}
        for i, j, sc, net, dd in cands[["i", "j", "score", "net", "days"]].itertuples(index=False):
            by_day.setdefault(int(i), []).append((sc, int(j), net, int(dd)))
        eq, cash, pos = [], 1.0, []
        for i in range(n):
            keep = []
            for p in pos:
                if p[3] <= i:
                    cash += p[2] * (1 + p[4])
                else:
                    keep.append(p)
            pos = keep
            val = cash + sum(p[2] * (Cv[i, p[0]] / p[1] if not np.isnan(Cv[i, p[0]]) else 1.0) for p in pos)
            eq.append(val)
            for sc, j, net, dd in sorted(by_day.get(i - 1, []), reverse=True):
                if len(pos) >= 10 or any(p[0] == j for p in pos) or np.isnan(Cv[i, j]):
                    continue
                alloc = min(cash, 0.10 * val)
                if alloc <= 0:
                    break
                cash -= alloc
                pos.append((j, Cv[i, j], alloc, i + max(dd, 1), net))
        s = pd.Series(eq, index=dates)
        res = {}
        for pn, lo, hi in PERIODS:
            x = s[(s.index.year >= lo) & (s.index.year <= hi)]
            sp = spy[(spy.index.year >= lo) & (spy.index.year <= hi)]
            yrs = (x.index[-1] - x.index[0]).days / 365.25
            mon = x.groupby(x.index.to_period("M")).last().pct_change().dropna()
            res[pn] = dict(yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1), 4),
                           max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                           months_positive=round(float((mon > 0).mean()), 3), worst_month=round(float(mon.min()), 4),
                           spy_yearly=round(float((sp.iloc[-1] / sp.iloc[0]) ** (1 / yrs) - 1), 4),
                           spy_max_drawdown=round(float((sp / sp.cummax() - 1).min()), 4))
        return res

    for name, sc in scored.items():
        top = sc.sort_values("score", ascending=False).groupby("wk").head(20)
        res = {}
        for pn, lo, hi in PERIODS:
            a = top[(top["yr"] >= lo) & (top["yr"] <= hi)]
            b = rc_w[(rc_w["yr"] >= lo) & (rc_w["yr"] <= hi)]
            diff = (a.groupby("wk")["net"].mean() - b.groupby("wk")["net"].mean()).dropna().values
            ci, p = E.boot(diff, block=3, seed=13)
            res[pn] = dict(model=stats(a), random=stats(b), weekly_diff=round(float(diff.mean()), 4), ci90=ci, p=p,
                           p_bonf=min(1.0, p * 3) if p is not None else None)
        res["passes"] = all(res[pp]["p_bonf"] is not None and res[pp]["p_bonf"] < 0.05 and res[pp]["weekly_diff"] > 0
                            and res[pp]["model"]["net_per_trade"] > 0 for pp, _, _ in PERIODS)
        res["portfolio"] = portfolio(sc)
        emit(name, res)
    rcp = rc.copy()
    rcp["score"] = np.random.default_rng(5).random(len(rcp))
    emit("random_portfolio", portfolio(rcp))
    print("SM3_DONE")


if __name__ == "__main__":
    main()
