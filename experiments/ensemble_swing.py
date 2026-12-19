"""One combined AI system for riding swings (owner 19.12: "תכניס מודולים נוספים של בינה מלאכותית", "כולם צריכים
לעבוד ביחד, לא כל אחד בנפרד"). Goal metric (his): net profit per trade and per month after costs, few bad months.

PRE-REGISTERED 2026-12-19 23:45 UTC, before any run on real data. Data, universe, Friday signals, features and the
trade rule are those of experiments/breakout_predict.py (B1: entry at t+1 close, stop -7%, trailing 12%, <= 40 days,
cost 0.25% per side). Lesson from that test: predicting the breakout is easy, profiting from it is not. So here the
final target is the trade itself: label = the B1 trade's net return > +2%.
Modules, all fitted only on data known before each test year:
  M1 setup model   : gradient boosting on the setup features -> P(breakout within 10 days).
  M2 shape model   : small neural net (sklearn MLP) on the last 30 daily returns and 30 volume ratios of the stock,
                     each scaled by the stock's own 60-day volatility -> P(profitable trade).
  M3 volume anomaly: isolation forest on volume features (dry-up, surge, up-day volume share) -> anomaly score.
  M4 market state  : per Friday, market features (SPY vs its 200-day average, SPY 20-day volatility, breadth = share of
                     eligible names above their 50-day average, 20-day change in breadth) -> gradient boosting that
                     predicts the week's average B1 trade outcome; the system trades that week only if > 0, else cash.
  Final model      : logistic regression on [M1, M2, M3 outputs + the setup features] -> one score per stock; top 20.
News sentiment is NOT in: there is no free news text history yet; it joins when that data exists.
Walk-forward with no leakage: for test year Y, modules are fitted on labels matured before Jan Y-1 and predict year
Y-1 (unseen by them); the final model and M4 are fitted on those Y-1 predictions plus earlier years' predictions
made the same way; then modules refit on labels matured before Jan Y (45 trading-day embargo: trades last <= 40)
and everything is applied to year Y. Test years 2020..2026.
Reported (2020-2026, and 2023-2026 alone): the whole system; the system without each module (ablation); the final
model alone without the gate; random picks with the same exits (traded every week, and only in the weeks the gate
trades). Metrics: trades, weeks in cash, win rate, avg win/loss, profit factor, net per trade, net per month (1/20 of
capital per trade), months positive, worst month, worst losing run in trade units; S&P on the same days as a
reference line only. A module "earns its place" only if removing it lowers net per month by at least 0.2 point in BOTH periods (AMENDED
23:55 UTC after a dry run on SYNTHETIC random data, where every module "earned" its place by noise), and the whole
system counts only if it also beats random picks in the same weeks in both periods.
Writes out/ensemble_swing.json, prints ENS_JSON checkpoints.
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import breakout_predict as BP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
OUT = {}
EMBARGO = 45
SEQ = 30


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/ensemble_swing.json", "w"), indent=1)
    print("ENS_JSON " + json.dumps({k: v}), flush=True)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    C, V, spy, f, elig, brk, hi60, spy200, spyvol = BP.build()
    dates = C.index
    pos = {t: i for i, t in enumerate(dates)}
    ret = C.pct_change(fill_method=None)
    vol60 = ret.rolling(60, min_periods=40).std()
    vrat = V / V.rolling(20, min_periods=15).median()
    above50 = (C > C.rolling(50, min_periods=35).mean()).where(elig)
    breadth = above50.sum(axis=1) / elig.sum(axis=1).replace(0, np.nan)
    wk = pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max()
    fridays = [pd.Timestamp(t) for t in sorted(wk.values) if pd.Timestamp(t).year >= 2017 and pos[pd.Timestamp(t)] + 3 < len(dates)]
    Cv, Bv, Rv, VRv, Sv = C.values, brk.values, ret.values, vrat.values, vol60.values
    col = {s: k for k, s in enumerate(C.columns)}
    spyv = spy.values
    rows, seqs = [], []
    for t in fridays:
        i = pos[t]
        e = elig.loc[t]
        syms = e.index[e.values]
        x = pd.DataFrame({k: v.loc[t, syms] for k, v in f.items()}).dropna()
        if len(x) < 100:
            continue
        x = x.rank(pct=True)
        cols = np.array([col[s] for s in x.index])
        win = Bv[i + 1:i + 1 + BP.H][:, cols] if i + 1 + BP.H < len(dates) else np.zeros((1, len(cols)), bool)
        x["y_brk"] = win.any(axis=0).astype(float)
        sd = Sv[i, cols]
        r = Rv[i - SEQ + 1:i + 1, cols] / np.where(sd > 0, sd, np.nan)
        v = np.log(np.clip(VRv[i - SEQ + 1:i + 1, cols], 1e-3, None))
        seqs.append(np.nan_to_num(np.vstack([r, v]).T, nan=0.0, posinf=0.0, neginf=0.0).astype("float32"))
        net, spr = [], []
        for c in cols:
            px = Cv[i + 1:i + 1 + BP.RULE[1] + 1, c]
            gr, n = E.sim_trade(px, BP.RULE)
            i1 = min(i + 1 + max(n, 1), len(dates) - 1)
            net.append(gr - 2 * BP.COST)
            spr.append(spyv[i1] / spyv[i + 1] - 1 if i + 1 < len(dates) else 0.0)
        x["net"], x["spy"] = net, spr
        x["date"], x["symbol"] = t, x.index
        x["m_spy200"], x["m_spyvol"] = float(spy200.loc[t]), float(spyvol.loc[t])
        b = breadth.loc[t]
        x["m_breadth"], x["m_dbreadth"] = float(b), float(b - breadth.iloc[max(0, i - 20)])
        rows.append(x.reset_index(drop=True))
    P = pd.concat(rows, ignore_index=True)
    X_seq = np.concatenate(seqs)
    P["y"] = (P["net"] > 0.02).astype(int)
    P["yr"] = P["date"].dt.year
    del f
    print(f"panel {len(P)} rows; profitable-trade base rate {P['y'].mean():.3f}", flush=True)
    feats = BP.FEATS
    mkt = ["m_spy200", "m_spyvol", "m_breadth", "m_dbreadth"]
    vfe = ["dryup", "upvol", "ldv", "r5", "vol20"]

    def matured(cut_year):
        cut = dates[max(0, dates.searchsorted(pd.Timestamp(f"{cut_year}-01-01")) - EMBARGO)]
        return (P["date"] <= cut).values

    def fit_modules(mask):
        tr = P[mask]
        m1 = HistGradientBoostingClassifier(random_state=0).fit(tr[feats], tr["y_brk"].astype(int))
        idx = np.where(mask)[0]
        rs = np.random.default_rng(0)
        sub = rs.choice(idx, min(len(idx), 300000), replace=False)
        m2 = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=25, early_stopping=True, random_state=0).fit(X_seq[sub], P["y"].values[sub])
        m3 = IsolationForest(n_estimators=100, random_state=0, max_samples=50000).fit(tr[vfe])
        return m1, m2, m3

    def apply(ms, sel):
        m1, m2, m3 = ms
        d = pd.DataFrame(index=P.index[sel])
        d["M1"] = m1.predict_proba(P.loc[sel, feats])[:, 1]
        d["M2"] = m2.predict_proba(X_seq[sel])[:, 1]
        d["M3"] = -m3.score_samples(P.loc[sel, vfe])
        return d

    # out-of-sample module predictions for every year 2019..2026 (modules fitted before each year)
    oos = []
    for Y in range(2019, 2027):
        sel = (P["yr"] == Y).values
        if not sel.any():
            continue
        oos.append(apply(fit_modules(matured(Y)), sel))
        print(f"  modules for {Y} done", flush=True)
    M = pd.concat(oos)
    Q = P.join(M, how="inner")
    emit("module_auc", {m: _auc_by_year(Q, m) for m in ("M1", "M2", "M3")})
    results, picks_store = {}, {}
    variants = {"system": ("M1", "M2", "M3", "gate"), "no_M1": ("M2", "M3", "gate"), "no_M2": ("M1", "M3", "gate"),
                "no_M3": ("M1", "M2", "gate"), "no_gate": ("M1", "M2", "M3"), "setup_only": ("gate",)}
    weekly = Q.groupby("date").agg(**{c: (c, "first") for c in mkt}, net=("net", "mean")).reset_index()
    weekly["yr"] = weekly["date"].dt.year
    for name, parts in variants.items():
        chosen = []
        for Y in range(2020, 2027):
            train = Q[(Q["yr"] < Y) & (Q["yr"] >= 2019)]
            train = train[train["date"] <= dates[max(0, dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - EMBARGO)]]
            test = Q[Q["yr"] == Y]
            if not len(test) or len(train) < 5000:
                continue
            xs = list(feats) + [m for m in ("M1", "M2", "M3") if m in parts]
            lr = LogisticRegression(max_iter=300, C=0.5).fit(train[xs], train["y"])
            sc = test[["date", "symbol", "net", "spy"]].copy()
            sc["score"] = lr.predict_proba(test[xs])[:, 1]
            trade_week = {}
            if "gate" in parts:
                wtr = weekly[(weekly["date"] <= dates[max(0, dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - EMBARGO)]) & (weekly["yr"] >= 2017)]
                g = HistGradientBoostingRegressor(random_state=0, max_iter=100).fit(wtr[mkt], wtr["net"])
                wte = weekly[weekly["yr"] == Y]
                trade_week = dict(zip(wte["date"], g.predict(wte[mkt]) > 0))
            for t, gg in sc.groupby("date"):
                if trade_week and not trade_week.get(t, True):
                    continue
                chosen.append(gg.nlargest(20, "score"))
        picks_store[name] = pd.concat(chosen) if chosen else pd.DataFrame()
        results[name] = {"2020_2026": _stats(picks_store[name], Q), "2023_2026": _stats(picks_store[name][picks_store[name]["date"].dt.year >= 2023], Q)}
        emit(name, results[name])
    rng = np.random.default_rng(1)
    rnd = pd.concat([g.sample(min(20, len(g)), random_state=int(rng.integers(1e9))) for _, g in Q[Q["yr"] >= 2020].groupby("date")])
    emit("random_every_week", {"2020_2026": _stats(rnd, Q), "2023_2026": _stats(rnd[rnd["date"].dt.year >= 2023], Q)})
    sysw = set(picks_store["system"]["date"]) if len(picks_store["system"]) else set()
    rg = rnd[rnd["date"].isin(sysw)]
    emit("random_gate_weeks", {"2020_2026": _stats(rg, Q), "2023_2026": _stats(rg[rg["date"].dt.year >= 2023], Q)})
    earn = {}
    for m, v in (("M1", "no_M1"), ("M2", "no_M2"), ("M3", "no_M3"), ("gate", "no_gate")):
        a, b = results["system"], results[v]
        earn[m] = all((a[p].get("net_per_month") or -9) >= (b[p].get("net_per_month") or -9) + 0.002 for p in ("2020_2026", "2023_2026"))
    rgw = OUT["random_gate_weeks"]
    earn["system_beats_random_same_weeks"] = all((results["system"][p].get("net_per_month") or -9) > (rgw[p].get("net_per_month") or 9)
                                                for p in ("2020_2026", "2023_2026"))
    emit("module_earns_its_place", earn)
    print("ENS_DONE")


def _auc_by_year(Q, m):
    from sklearn.metrics import roc_auc_score
    out = {}
    for y, g in Q.groupby("yr"):
        if g["y"].nunique() == 2:
            out[str(y)] = round(float(roc_auc_score(g["y"], g[m])), 3)
    return out


def _stats(df, Q):
    if df is None or not len(df):
        return {}
    r = df["net"].values
    w, l = r[r > 0], r[r <= 0]
    allw = Q[Q["date"] >= df["date"].min()]["date"].unique()
    mon = df.groupby(df["date"].dt.to_period("M"))["net"].agg(["mean", "count"])
    allm = pd.period_range(df["date"].min(), df["date"].max(), freq="M")
    mon_net = (mon["mean"] * mon["count"] / 20).reindex(allm, fill_value=0.0)
    cum = np.cumsum(df.sort_values("date")["net"].values)
    return dict(trades=int(len(r)), weeks_traded=int(df["date"].nunique()), weeks_in_cash=int(len(allw) - df["date"].nunique()),
                win_rate=round(float((r > 0).mean()), 3), avg_win=round(float(w.mean()), 4) if len(w) else None,
                avg_loss=round(float(l.mean()), 4) if len(l) else None,
                profit_factor=round(float(w.sum() / -l.sum()), 3) if l.sum() < 0 else None,
                net_per_trade=round(float(r.mean()), 4), spy_same_days=round(float(df["spy"].mean()), 4),
                net_per_month=round(float(mon_net.mean()), 4), months_positive=round(float((mon_net > 0).mean()), 3),
                worst_month=round(float(mon_net.min()), 4),
                worst_run_trade_units=round(float((cum - np.maximum.accumulate(cum)).min()), 2))


if __name__ == "__main__":
    main()
