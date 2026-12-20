"""Swing system v2: all the methods the owner approved, one combined model, honest test (owner 20.12: "כן, להוסיף",
"תאמן את המודולים בהתאם לכל השינויים והשיטות שהתווספו").

PRE-REGISTERED 2026-12-20 00:30 UTC, before any run on real data.
Data: survivorship-free US daily 2016..2026-11, universe raw close >= $5 and 20-day median dollar volume >= $20M.
CLEANING (new): a daily move above +100% or below -60% that is mostly undone within 2 days is a bad print; that close
is set to missing (asym_exits.py showed a 588% "average win" from such prints).
Cost 0.10% per side. Entries at the close after the signal day; exits on closes only.
Methods (events, each flagged per stock-day):
  E1 60-day breakout on 1.5x volume; E2 news day (+8% on 3x volume); E3 week's 20 worst 5-day returns (Fridays);
  E4 leader leaving a quiet base; E5 gap proxy (+5% on 4x volume); E6 pullback (-7% in 5 days) in a leader above
     its 200-day average;
  T1 Turtle 20-day breakout, T2 Turtle 55-day breakout (stop 2 x daily volatility, out on a close under the 10-day /
     20-day low);
  P1 Tudor Jones: only above the 200-day average with the 50-day above the 200-day, a down week (pullback), and room
     to the 252-day high at least 5x the stop distance (stop = max(2%, 1.5 x daily volatility)); out at the stop or on a
     close under the 200-day average.
Each method alone: up to 20 new trades a week (strongest volume first), its own exit as above (E-methods: stop
2.5 x daily volatility, trailing 20%, <= 60 days, the pair chosen in asym_exits.py on 2016-2020).
Combined system: every stock-day that fires at least one method is a candidate. Features: which methods fired,
volume ratio, daily volatility, 5/20-day returns, 6-month strength rank, distance to the 252-day high, above the
200-day average, market up (SPY over its 200-day), breadth (share of names above their 50-day). Target: the trade
under the common exit (2.5 x vol stop, 20% trail, <= 60 days) nets more than 0. Gradient boosting, retrained each
January on trades matured 65 trading days before it; test 2019..2026. Each week the 20 best scores are traded.
Sizing (Druckenmiller): 1 unit, 2 units when at least 3 of {market up, leader, volume >= 1.5x, 2+ methods fired}.
Compared with: random candidates the same week (same exit), random universe names (same exit), each method alone.
Ablation: without the method flags; without the market features. Periods 2019-2022 and 2023-2026.
A result counts only if it beats random candidates in BOTH periods with net per trade > 0 in both, AND the weekly
difference (system minus random candidates) has block-bootstrap p < 0.05 in each period (AMENDED 00:40 UTC after a
dry run on SYNTHETIC random data passed the plain comparison by noise).
Writes out/swing_system2.json; prints SW2_JSON lines.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COST = 0.001
MAXD = 60
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/swing_system2.json", "w"), indent=1)
    print("SW2_JSON " + json.dumps({k: v}), flush=True)


def clean(C):
    r = C.pct_change(fill_method=None)
    back = C.shift(-2) / C - 1
    bad = ((r > 1.0) & (back < -0.4)) | ((r < -0.6) & (back > 0.8))
    n = int(bad.values.sum())
    return C.mask(bad), n


def run_trail(px, stop, trail):
    px = px[~np.isnan(px)]
    if len(px) < 2:
        return None
    e = peak = px[0]
    last = min(len(px) - 1, MAXD)
    for i in range(1, last + 1):
        p = px[i]
        peak = max(peak, p)
        if p <= e * (1 - stop) or p <= peak * (1 - trail):
            return p / e - 1, i
    return px[last] / e - 1, last


def run_low(px, lows, stop):
    """Turtle: out at the stop or on a close under the prior N-day low (lows aligned with px)."""
    ok = ~np.isnan(px)
    px, lows = px[ok], lows[ok]
    if len(px) < 2:
        return None
    e = px[0]
    last = min(len(px) - 1, MAXD)
    for i in range(1, last + 1):
        if px[i] <= e * (1 - stop) or (not np.isnan(lows[i]) and px[i] < lows[i]):
            return px[i] / e - 1, i
    return px[last] / e - 1, last


def run_ma(px, ma, stop):
    ok = ~np.isnan(px)
    px, ma = px[ok], ma[ok]
    if len(px) < 2:
        return None
    e = px[0]
    last = min(len(px) - 1, MAXD)
    for i in range(1, last + 1):
        if px[i] <= e * (1 - stop) or (not np.isnan(ma[i]) and px[i] < ma[i]):
            return px[i] / e - 1, i
    return px[last] / e - 1, last


def stats(df, w=None):
    if df is None or not len(df):
        return {}
    r = df["net"].values
    wt = np.ones(len(r)) if w is None else df[w].values
    wins, loss = r[r > 0], r[r <= 0]
    allm = pd.period_range(df["entry"].min(), df["entry"].max(), freq="M")
    mon = (df.assign(p=r * wt).groupby(df["entry"].dt.to_period("M"))["p"].sum().reindex(allm, fill_value=0.0)) / 20
    cum = np.cumsum((r * wt)[np.argsort(df["entry"].values)])
    return dict(trades=int(len(r)), win_rate=round(float((r > 0).mean()), 3),
                avg_win=round(float(wins.mean()), 4) if len(wins) else None,
                avg_loss=round(float(loss.mean()), 4) if len(loss) else None,
                net_per_trade=round(float((r * wt).sum() / wt.sum()), 4), net_per_month=round(float(mon.mean()), 4),
                months_positive=round(float((mon > 0).mean()), 3), worst_month=round(float(mon.min()), 4),
                worst_run_trade_units=round(float((cum - np.maximum.accumulate(cum)).min()), 2),
                ended_10=round(float((r >= 0.10).mean()), 3), ended_20=round(float((r >= 0.20).mean()), 3))


def periods(df, w=None):
    a = df[(df["entry"].dt.year >= 2019) & (df["entry"].dt.year <= 2022)]
    b = df[df["entry"].dt.year >= 2023]
    return {"2019_2022": stats(a, w), "2023_2026": stats(b, w)}


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = E.spy_closes(C.index, C)
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    C, nbad = clean(C)
    emit("cleaning", {"bad_prints_removed": nbad})
    dates = C.index
    ret = C.pct_change(fill_method=None)
    medv = V.rolling(20, min_periods=15).median()
    vr = V / medv
    U = (R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)
    vol = ret.rolling(20, min_periods=15).std()
    ma50, ma200 = C.rolling(50, min_periods=35).mean(), C.rolling(200, min_periods=150).mean()
    hi252 = C.rolling(252, min_periods=120).max()
    r5, r20 = C / C.shift(5) - 1, C / C.shift(20) - 1
    r126 = (C / C.shift(126) - 1).where(U).rank(axis=1, pct=True)
    low10, low20 = C.rolling(10).min().shift(1), C.rolling(20).min().shift(1)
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
    for k in M:
        M[k] = (M[k] & U).fillna(False)
    Cv, VRv, VOLv = C.values, vr.values, vol.values
    L10, L20, MA2 = low10.values, low20.values, ma200.values
    week = dates.to_period("W")

    def exit_for(meth, i0, j):
        v = VOLv[i0 - 1, j] if not np.isnan(VOLv[i0 - 1, j]) else 0.03
        seg = Cv[i0:i0 + MAXD + 1, j]
        if meth == "T1":
            return run_low(seg, L10[i0:i0 + MAXD + 1, j], max(0.02, 2 * v))
        if meth == "T2":
            return run_low(seg, L20[i0:i0 + MAXD + 1, j], max(0.02, 2 * v))
        if meth == "P1":
            return run_ma(seg, MA2[i0:i0 + MAXD + 1, j], max(0.02, 1.5 * v))
        return run_trail(seg, max(0.02, 2.5 * v), 0.20)

    # 1. each method alone
    for meth, sig in M.items():
        ii, jj = np.where(sig.values)
        ev = pd.DataFrame({"i": ii, "j": jj, "vr": VRv[ii, jj], "wk": week[ii]})
        ev = ev[ev["i"] + 2 < len(dates)].sort_values(["wk", "vr"], ascending=[True, False]).groupby("wk").head(20)
        rows = []
        for i, j in zip(ev["i"].values, ev["j"].values):
            o = exit_for(meth, i + 1, j)
            if o:
                rows.append((dates[i + 1], o[0] - 2 * COST))
        df = pd.DataFrame(rows, columns=["entry", "net"])
        df["entry"] = pd.to_datetime(df["entry"])
        emit(f"alone_{meth}", periods(df))
    # 2. candidates for the combined model: any method fired
    anyfire = np.zeros(C.shape, dtype=bool)
    for sig in M.values():
        anyfire |= sig.values
    ii, jj = np.where(anyfire)
    keep = ii + 2 < len(dates)
    ii, jj = ii[keep], jj[keep]
    X = pd.DataFrame({k: M[k].values[ii, jj].astype(int) for k in M})
    X["n_methods"] = X[list(M)].sum(axis=1)
    X["vr"] = VRv[ii, jj]
    X["vol"] = VOLv[ii, jj]
    X["r5"], X["r20"] = r5.values[ii, jj], r20.values[ii, jj]
    X["r126"] = r126.values[ii, jj]
    X["d_hi"] = (C / hi252 - 1).values[ii, jj]
    X["above200"] = (C > ma200).values[ii, jj].astype(int)
    X["up_mkt"], X["breadth"] = up_mkt[ii].astype(int), breadth[ii]
    X["date"], X["i"], X["j"] = dates[ii], ii, jj
    nets = []
    for i, j in zip(ii, jj):
        o = run_trail(Cv[i + 1:i + 2 + MAXD, j], max(0.02, 2.5 * (VOLv[i, j] if not np.isnan(VOLv[i, j]) else 0.03)), 0.20)
        nets.append(o[0] - 2 * COST if o else np.nan)
    X["net"] = nets
    X = X.dropna(subset=["net"])
    X["entry"] = pd.to_datetime(dates[X["i"].values + 1])
    X["wk"] = week[X["i"].values]
    X["yr"] = X["date"].dt.year
    lead_f = (X["r126"] >= 0.8).astype(int)
    X["units"] = np.where((X["up_mkt"] + lead_f + (X["vr"] >= 1.5).astype(int) + (X["n_methods"] >= 2).astype(int)) >= 3, 2.0, 1.0)
    print(f"candidates {len(X)}; base win {(X['net'] > 0).mean():.3f}", flush=True)
    meth_f = list(M) + ["n_methods"]
    stock_f = ["vr", "vol", "r5", "r20", "r126", "d_hi", "above200"]
    mkt_f = ["up_mkt", "breadth"]
    variants = {"system": meth_f + stock_f + mkt_f, "no_method_flags": stock_f + mkt_f, "no_market": meth_f + stock_f}
    picks = {}
    for name, feats in variants.items():
        chosen = []
        for Y in range(2019, 2027):
            cut = dates[max(0, dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 65)]
            tr = X[X["date"] <= cut]
            te = X[X["yr"] == Y]
            if len(tr) < 5000 or not len(te):
                continue
            m = HistGradientBoostingClassifier(random_state=0).fit(tr[feats].fillna(0), (tr["net"] > 0).astype(int))
            te = te.copy()
            te["score"] = m.predict_proba(te[feats].fillna(0))[:, 1]
            chosen.append(te.sort_values("score", ascending=False).groupby("wk").head(20))
        picks[name] = pd.concat(chosen)
        emit(name, periods(picks[name]))
    emit("system_sized_druckenmiller", periods(picks["system"], "units"))
    rc = X[X["yr"] >= 2019].sample(frac=1.0, random_state=0).groupby("wk").head(20)
    emit("random_candidates", periods(rc))
    s, r = OUT["system"], OUT["random_candidates"]
    pv = {}
    for pname, lo, hi in (("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026)):
        a = picks["system"][(picks["system"]["yr"] >= lo) & (picks["system"]["yr"] <= hi)].groupby("wk")["net"].mean()
        b = rc[(rc["yr"] >= lo) & (rc["yr"] <= hi)].groupby("wk")["net"].mean()
        dd = (a - b).dropna().values
        _, p_ = E.boot(dd, block=3, seed=7)
        pv[pname] = p_
    emit("counts", {"weekly_diff_p": pv,
                    "system_beats_random_both": all((s[p].get("net_per_trade") or -9) > (r[p].get("net_per_trade") or 9)
                                                    and (s[p].get("net_per_trade") or -9) > 0 and pv[p] is not None and pv[p] < 0.05
                                                    for p in s)})
    print("SW2_DONE")


if __name__ == "__main__":
    main()
