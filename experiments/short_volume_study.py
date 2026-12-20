"""Short selling as a trading signal (owner 20.12: "תבדוק מכירות בחסר").

PRE-REGISTERED 2026-12-20 ~06:35 UTC, before any short-volume result was seen.
Data: FINRA daily short volume (off-exchange TRF trades, CNMSshvol files, 2018-2026; from data_free_extra.py run
50554302972). A day's file is published after that day's close, so a signal uses files up to the signal day and the
entry is at the NEXT trading day's close. Prices: the survivorship-free New York daily dataset (split-adjusted).
Liquid: raw close >= $5 and 20-day median dollar volume >= $20M; only stock-days with FINRA data.
  svr5  = short volume / total volume over the last 5 days (sums)
  svrz  = (svr5 - its mean over the previous 60 trading days) / their standard deviation (>= 40 days)
Weekly, at the last trading day of each week:
  L1 low short pressure  : the 20 lowest svrz, bought, held 20 trading days.
  S1 high short pressure : the 20 highest svrz, SOLD SHORT, held 20 trading days (borrow fees not included).
Baseline: 20 random liquid stocks with FINRA data the same week, same direction and holding.
Cost 0.10% per side. Test: weekly mean (method - random), 3-week block bootstrap, Bonferroni x2, periods 2019-2022 and
2023-2026 (2018 information). PASS: p_bonf < 0.05, positive difference and positive net in BOTH periods.
Also: 5-day holding (reported, not tested), the decile spread of 20-day returns by svrz, the 10-position portfolio of
L1, and (c) svr5 / svrz / their 5-day change added to swing_model3.py's "reg" model: they HELP only if the model with
them beats the model without by >= 0.2 point per trade with weekly bootstrap p < 0.05 in both periods.
Usage: short_volume_study.py --sv-run 50554302972. Writes out/short_volume_study.json; prints SV_JSON lines.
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

COST, H = 0.001, 20
OUT = {}
ARGS = sys.argv[1:]
PERIODS = (("2018", 2018, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/short_volume_study.json", "w"), indent=1)
    print("SV_JSON " + json.dumps({k: v}), flush=True)


def fetch(run_id):
    if os.environ.get("LOCAL_DIR"):
        return os.path.join(os.environ["LOCAL_DIR"], "short_volume.parquet")
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == "experiment-output"][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/sv.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    with zipfile.ZipFile("/tmp/sv.zip") as z:
        z.extract("short_volume.parquet", "/tmp/sv")
    return "/tmp/sv/short_volume.parquet"


def main():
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
    sv = pd.read_parquet(fetch(ARGS[ARGS.index("--sv-run") + 1]))
    sv["symbol"] = sv["Symbol"].astype(str).str.replace(".", "-", regex=False).str.replace("/", "-", regex=False)
    sv = sv[sv["symbol"].isin(set(C.columns))]
    sv = sv.groupby(["date", "symbol"], as_index=False)[["ShortVolume", "TotalVolume"]].sum()
    SH = sv.pivot(index="date", columns="symbol", values="ShortVolume").reindex(index=C.index, columns=C.columns)
    TO = sv.pivot(index="date", columns="symbol", values="TotalVolume").reindex(index=C.index, columns=C.columns)
    del sv
    has = TO.notna() & (TO > 0)
    svr5 = SH.rolling(5, min_periods=4).sum() / TO.rolling(5, min_periods=4).sum()
    mu = svr5.shift(1).rolling(60, min_periods=40).mean()
    sd = svr5.shift(1).rolling(60, min_periods=40).std()
    svrz = (svr5 - mu) / sd.replace(0, np.nan)
    U = ((R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6) & has).fillna(False)
    dates = C.index
    n = len(dates)
    first = dates[has.any(axis=1).values][0]
    emit("data", dict(first_day=str(first.date()), stock_days_with_data=int(has.values.sum()),
                      symbols_with_data=int(has.any().sum()), avg_svr=round(float(np.nanmean(svr5.values)), 3)))
    Cv, Uv, Zv = C.values, U.values, svrz.values
    wk = dates.to_period("W")
    fridays = [i for i in range(n - 1) if wk[i] != wk[i + 1] and dates[i] >= first + pd.Timedelta(days=100)]

    def ret(i_e, j, h):
        seg = Cv[i_e:min(i_e + h, n - 1) + 1, j]
        seg = seg[~np.isnan(seg)]
        return seg[-1] / seg[0] - 1 if len(seg) >= 2 else np.nan

    rng = np.random.default_rng(31)
    rows = []
    deciles = []
    for i in fridays:
        ok = np.where(Uv[i] & ~np.isnan(Zv[i]))[0]
        if len(ok) < 100 or i + 2 >= n:
            continue
        z = Zv[i, ok]
        order = ok[np.argsort(z)]
        picks = {"L1": order[:20], "S1": order[-20:], "RND": rng.choice(ok, 20, replace=False)}
        for name, js in picks.items():
            for j in js:
                r20, r5 = ret(i + 1, j, H), ret(i + 1, j, 5)
                if np.isnan(r20):
                    continue
                rows.append((dates[i], name, j, r20, r5))
        q = pd.qcut(z, 10, labels=False, duplicates="drop")
        f20 = np.array([ret(i + 1, j, H) for j in ok])
        for k in range(10):
            m = f20[(q == k) & ~np.isnan(f20)]
            if len(m):
                deciles.append((dates[i], k, float(m.mean())))
    T = pd.DataFrame(rows, columns=["date", "m", "j", "r20", "r5"])
    T["yr"], T["wk"] = T["date"].dt.year, T["date"].dt.to_period("W")
    T["net"] = np.where(T["m"] == "S1", -T["r20"], T["r20"]) - 2 * COST
    T["net5"] = np.where(T["m"] == "S1", -T["r5"], T["r5"]) - 2 * COST
    rnd = T[T["m"] == "RND"]
    for name, sign in (("L1", 1), ("S1", -1)):
        a_all = T[T["m"] == name]
        res = {}
        for pn, lo, hi in PERIODS:
            a = a_all[(a_all["yr"] >= lo) & (a_all["yr"] <= hi)]
            b = rnd[(rnd["yr"] >= lo) & (rnd["yr"] <= hi)]
            if len(a) < 100:
                res[pn] = dict(trades=int(len(a)))
                continue
            b_net = sign * b["r20"] - 2 * COST
            diff = (a.groupby("wk")["net"].mean() - b_net.groupby(b["wk"]).mean()).dropna().values
            ci, p = E.boot(diff, block=3, seed=37)
            res[pn] = dict(trades=int(len(a)), net_per_trade=round(float(a["net"].mean()), 4),
                           random_same_week=round(float(b_net.mean()), 4), weekly_diff=round(float(diff.mean()), 4),
                           ci90=ci, p=p, p_bonf=min(1.0, p * 2) if p is not None else None,
                           win_rate=round(float((a["net"] > 0).mean()), 3), net_5days=round(float(a["net5"].mean()), 4),
                           random_5days=round(float((sign * b["r5"] - 2 * COST).mean()), 4))
        res["passes"] = all(res[pp].get("p_bonf") is not None and res[pp]["p_bonf"] < 0.05 and res[pp]["weekly_diff"] > 0
                            and res[pp]["net_per_trade"] > 0 for pp in ("2019_2022", "2023_2026"))
        emit(name, res)
    D = pd.DataFrame(deciles, columns=["date", "dec", "r20"])
    D["yr"] = D["date"].dt.year
    emit("deciles_r20_low_to_high_svrz", {pn: [round(float(x), 4) for x in D[(D["yr"] >= lo) & (D["yr"] <= hi)].groupby("dec")["r20"].mean().values]
                                          for pn, lo, hi in PERIODS})
    # portfolio of L1 (10 positions, 10% each, hold 20 days)
    by_day = {}
    for dt, j in T[T["m"] == "L1"][["date", "j"]].itertuples(index=False):
        i_e = dates.searchsorted(dt) + 1
        by_day.setdefault(int(i_e), []).append(int(j))
    eq, cash, pos = [], 1.0, []
    for i in range(n):
        keep = []
        for q_ in pos:
            if q_[3] <= i:
                px = Cv[i, q_[0]]
                cash += q_[2] * ((px / q_[1]) if not np.isnan(px) else 1.0) * (1 - COST)
            else:
                keep.append(q_)
        pos = keep
        val = cash + sum(q_[2] * (Cv[i, q_[0]] / q_[1] if not np.isnan(Cv[i, q_[0]]) else 1.0) for q_ in pos)
        eq.append(val)
        for j in by_day.get(i, []):
            if len(pos) >= 10 or any(q_[0] == j for q_ in pos) or np.isnan(Cv[i, j]):
                continue
            alloc = min(cash, 0.10 * val)
            if alloc <= 0:
                break
            cash -= alloc
            pos.append((j, Cv[i, j], alloc * (1 - COST), i + H))
    s = pd.Series(eq, index=dates)
    port = {}
    for pn, lo, hi in PERIODS[1:]:
        x = s[(s.index.year >= lo) & (s.index.year <= hi)]
        spx = spy[(spy.index.year >= lo) & (spy.index.year <= hi)]
        y = (x.index[-1] - x.index[0]).days / 365.25
        port[pn] = dict(yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / y) - 1), 4),
                        max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                        spy_yearly=round(float((spx.iloc[-1] / spx.iloc[0]) ** (1 / y) - 1), 4),
                        spy_max_drawdown=round(float((spx / spx.cummax() - 1).min()), 4))
    emit("portfolio_L1", port)
    # (c) as model features
    del R, V, SH, TO, mu, sd, U, T
    import swing_model3 as S3
    from patterns_model import walk
    B = S3.build()
    X, feats, bd = B["X"], B["feats"], B["dates"]
    colpos = {s_: k for k, s_ in enumerate(C.columns)}
    jmap = np.array([colpos.get(s_, -1) for s_ in B["columns"]])
    jj = jmap[X["j"].values]
    ii = C.index.get_indexer(bd[X["i"].values])
    okk = (jj >= 0) & (ii >= 0)
    sv5, svz = svr5.values, Zv
    X["svr5"] = np.where(okk, sv5[np.maximum(ii, 0), np.maximum(jj, 0)], np.nan)
    X["svrz"] = np.where(okk, svz[np.maximum(ii, 0), np.maximum(jj, 0)], np.nan)
    ch = (svr5 - svr5.shift(5)).values
    X["svr_chg5"] = np.where(okk, ch[np.maximum(ii, 0), np.maximum(jj, 0)], np.nan)
    X = X[X["date"] >= first + pd.Timedelta(days=100)].copy()
    lab = lambda df: df["net"].clip(-0.5, 1.0)  # noqa: E731
    A = walk(X, feats, bd, lab).sort_values("score", ascending=False).groupby("wk").head(20)
    Bm = walk(X, feats + ["svr5", "svrz", "svr_chg5"], bd, lab).sort_values("score", ascending=False).groupby("wk").head(20)
    res = {}
    for pn, lo, hi in PERIODS[1:]:
        a = A[(A["yr"] >= lo) & (A["yr"] <= hi)]
        b = Bm[(Bm["yr"] >= lo) & (Bm["yr"] <= hi)]
        diff = (b.groupby("wk")["net"].mean() - a.groupby("wk")["net"].mean()).dropna().values
        ci, p = E.boot(diff, block=3, seed=41)
        res[pn] = dict(without=round(float(a["net"].mean()), 4), with_short_volume=round(float(b["net"].mean()), 4),
                       weekly_diff=round(float(diff.mean()), 4), ci90=ci, p=p)
    res["helps"] = all(res[pp]["weekly_diff"] >= 0.002 and res[pp]["p"] is not None and res[pp]["p"] < 0.05
                       for pp, _, _ in PERIODS[1:])
    emit("model_plus_short_volume", res)
    print("SV_DONE")


if __name__ == "__main__":
    main()
