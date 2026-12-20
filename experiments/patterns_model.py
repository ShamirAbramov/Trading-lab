"""Chart patterns as extra knowledge for the models (owner 20.12: "שימוש מקסימלי בתבניות").

PRE-REGISTERED 2026-12-20 ~06:30 UTC, before the run (the pattern signals come from patterns_study.py's run, which
had not finished when this was written).
(a) Do patterns improve the swing model? swing_model3.py's candidates and "reg" model (net clipped to [-50%, +100%]),
    walk-forward 2019-2026, each week's best 20. Variant A = its features; variant B = A + 14 flags "this pattern
    signalled on this stock in the last 5 trading days" + counts of long and short patterns. Patterns HELP only if
    B beats A by >= 0.2 point per trade with a weekly bootstrap p < 0.05 in BOTH 2019-2022 and 2023-2026.
(b) Can a model pick the good pattern signals? Candidates = every long pattern signal (with its own stop, target and
    time limit); features = pattern type, reward/risk, stop and target distance, and the market/stock features of (a);
    label = the signal's net (clipped); same walk-forward. Each week's best 20 against the random twins of the same
    signals (same stock, same year, similar volatility). PASS: p_bonf (x2: (a), (b)) < 0.05, positive difference and
    positive net in both periods; also the 10-position portfolio.
Usage: patterns_model.py --patterns-run RUN_ID. Writes out/patterns_model.json; prints PM_JSON lines.
"""
import json
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import swing_model3 as S3  # noqa: E402

OUT = {}
ARGS = sys.argv[1:]
PERIODS = (("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))
NAMES = ["BAT", "GARTLEY", "BUTTERFLY", "CRAB", "CYPHER", "DOUBLE_BOTTOM", "INV_HS", "ASC_TRIANGLE", "SYM_TRIANGLE",
         "FALLING_WEDGE", "BULL_FLAG", "CUP_HANDLE", "HEAD_SHOULDERS", "DOUBLE_TOP"]
SHORT = {"HEAD_SHOULDERS", "DOUBLE_TOP"}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/patterns_model.json", "w"), indent=1)
    print("PM_JSON " + json.dumps({k: v}), flush=True)


def fetch_signals(run_id):
    if os.environ.get("LOCAL_DIR"):
        return pd.read_parquet(os.path.join(os.environ["LOCAL_DIR"], "pattern_signals.parquet"))
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == "experiment-output"][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/pt.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    with zipfile.ZipFile("/tmp/pt.zip") as z:
        z.extract("pattern_signals.parquet", "/tmp/pt")
    return pd.read_parquet("/tmp/pt/pattern_signals.parquet")


def walk(X, feats, dates, label):
    from sklearn.ensemble import HistGradientBoostingRegressor
    parts = []
    for Y in range(2019, 2027):
        cut = dates[max(0, dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 65)]
        tr, te = X[X["date"] <= cut], X[X["yr"] == Y].copy()
        if len(tr) < 2000 or not len(te):
            continue
        m = HistGradientBoostingRegressor(random_state=0, max_iter=200).fit(tr[feats].fillna(0), label(tr))
        te["score"] = m.predict(te[feats].fillna(0))
        parts.append(te)
    return pd.concat(parts) if parts else X.iloc[:0].assign(score=[])


def main():
    B = S3.build()
    X, feats, dates, n, Cv, spy, cols, arr = B["X"], B["feats"], B["dates"], B["n"], B["Cv"], B["spy"], B["columns"], B["arr"]
    sig = fetch_signals(ARGS[ARGS.index("--patterns-run") + 1])
    col = {s: k for k, s in enumerate(cols)}
    sig = sig[sig["symbol"].isin(col)].copy()
    sig["jj"] = sig["symbol"].map(col)
    # (a) recent-pattern flags on the swing candidates
    flag = {nm: np.zeros(Cv.shape, dtype=bool) for nm in NAMES}
    for nm, t, j in sig[["name", "t", "jj"]].itertuples(index=False):
        if nm in flag:
            flag[nm][t:min(t + 5, n), j] = True
    ii, jj = X["i"].values, X["j"].values
    pf = []
    for nm in NAMES:
        X["pat_" + nm] = flag[nm][ii, jj].astype(int)
        pf.append("pat_" + nm)
    X["pat_long_n"] = X[[f"pat_{k}" for k in NAMES if k not in SHORT]].sum(axis=1)
    X["pat_short_n"] = X[[f"pat_{k}" for k in SHORT]].sum(axis=1)
    pf += ["pat_long_n", "pat_short_n"]
    emit("swing_candidates_with_a_pattern", round(float((X["pat_long_n"] + X["pat_short_n"] > 0).mean()), 3))
    lab = lambda d: d["net"].clip(-0.5, 1.0)  # noqa: E731
    A = walk(X, feats, dates, lab).sort_values("score", ascending=False).groupby("wk").head(20)
    Bm = walk(X, feats + pf, dates, lab).sort_values("score", ascending=False).groupby("wk").head(20)
    res = {}
    for pn, lo, hi in PERIODS:
        a = A[(A["yr"] >= lo) & (A["yr"] <= hi)]
        b = Bm[(Bm["yr"] >= lo) & (Bm["yr"] <= hi)]
        diff = (b.groupby("wk")["net"].mean() - a.groupby("wk")["net"].mean()).dropna().values
        ci, p = E.boot(diff, block=3, seed=23)
        res[pn] = dict(without_patterns=round(float(a["net"].mean()), 4), with_patterns=round(float(b["net"].mean()), 4),
                       weekly_diff=round(float(diff.mean()), 4), ci90=ci, p=p)
    res["patterns_help"] = all(res[pp]["weekly_diff"] >= 0.002 and res[pp]["p"] is not None and res[pp]["p"] < 0.05
                               for pp, _, _ in PERIODS)
    emit("a_swing_model_plus_patterns", res)
    # (b) model over the long pattern signals
    P = sig[~sig["name"].isin(SHORT)].dropna(subset=["rnd"]).copy()
    t, j = P["t"].values, P["jj"].values
    for k, a_ in arr.items():
        P[k] = a_[t] if a_.ndim == 1 else a_[t, j]
    for nm in NAMES:
        if nm not in SHORT:
            P["is_" + nm] = (P["name"] == nm).astype(int)
    P["date"] = dates[t]
    P["yr"] = P["date"].dt.year
    P["wk"] = P["date"].dt.to_period("W")
    fb = list(arr) + ["rr", "sp", "tp"] + [c for c in P.columns if c.startswith("is_")]
    Sb = walk(P, fb, dates, lab).sort_values("score", ascending=False).groupby("wk").head(20)
    res = {}
    for pn, lo, hi in PERIODS:
        a = Sb[(Sb["yr"] >= lo) & (Sb["yr"] <= hi)]
        allp = P[(P["yr"] >= lo) & (P["yr"] <= hi)]
        diff = (a["net"] - a["rnd"]).groupby(a["wk"]).mean().values
        ci, p = E.boot(diff, block=3, seed=29)
        res[pn] = dict(trades=int(len(a)), model_net=round(float(a["net"].mean()), 4), twins=round(float(a["rnd"].mean()), 4),
                       all_signals_net=round(float(allp["net"].mean()), 4), diff=round(float((a["net"] - a["rnd"]).mean()), 4),
                       win_rate=round(float((a["net"] > 0).mean()), 3), ci90=ci, p=p, p_bonf=min(1.0, p * 2) if p is not None else None)
    res["passes"] = all(res[pp]["p_bonf"] is not None and res[pp]["p_bonf"] < 0.05 and res[pp]["diff"] > 0
                        and res[pp]["model_net"] > 0 for pp, _, _ in PERIODS)
    # portfolio of the model's choices (10 positions)
    by_day = {}
    for ei, jx, sc, net, dd in Sb[["ei", "jj", "score", "net", "days"]].itertuples(index=False):
        by_day.setdefault(int(ei), []).append((sc, int(jx), net, int(dd)))
    eq, cash, pos = [], 1.0, []
    for i in range(n):
        keep = []
        for q in pos:
            if q[3] <= i:
                cash += q[2] * (1 + q[4])
            else:
                keep.append(q)
        pos = keep
        val = cash + sum(q[2] * (Cv[i, q[0]] / q[1] if not np.isnan(Cv[i, q[0]]) else 1.0) for q in pos)
        eq.append(val)
        for sc, jx, net, dd in sorted(by_day.get(i, []), reverse=True):
            if len(pos) >= 10 or any(q[0] == jx for q in pos) or np.isnan(Cv[i, jx]):
                continue
            alloc = min(cash, 0.10 * val)
            if alloc <= 0:
                break
            cash -= alloc
            pos.append((jx, Cv[i, jx], alloc, i + max(dd, 1), net))
    s = pd.Series(eq, index=dates)
    port = {}
    for pn, lo, hi in PERIODS:
        x = s[(s.index.year >= lo) & (s.index.year <= hi)]
        spx = spy[(spy.index.year >= lo) & (spy.index.year <= hi)]
        y = (x.index[-1] - x.index[0]).days / 365.25
        port[pn] = dict(yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / y) - 1), 4),
                        max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                        spy_yearly=round(float((spx.iloc[-1] / spx.iloc[0]) ** (1 / y) - 1), 4),
                        spy_max_drawdown=round(float((spx / spx.cummax() - 1).min()), 4))
    res["portfolio"] = port
    emit("b_model_over_pattern_signals", res)
    print("PM_DONE")


if __name__ == "__main__":
    main()
