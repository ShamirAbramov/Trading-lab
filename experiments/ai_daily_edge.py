"""AI daily edge test (owner 19.12: "עדיפות ראשונה"; goal: winners must cover losers after costs).

PRE-REGISTERED 2026-12-19 20:10 UTC, before any run. Nothing below is tuned after seeing results.

Data: the survivorship-free US daily set (experiments/us_daily_build.py, data-sources run 49658805646 artifact:
date, symbol, listing_end, close_split, close_raw, volume; Alpaca SIP, 2016-01..2026-11, delisted included).
Benchmark: SPY daily closes (Yahoo), price only (the stock closes are price-only too).

Universe at each signal date t (point in time): raw close >= $5 and 20-day median dollar volume >= $20M.
Features at t, from closes and volumes up to and including t only, turned into cross-sectional percentiles per
date: returns over 5, 20, 60, 120 days; 12-1 month momentum (t-252..t-21); 20-day and 60-day daily volatility;
distance from the 252-day high; 20-day median dollar volume; volume today vs its 20-day median; 5-day return
minus the 20-day return (short reversal).
Model: sklearn HistGradientBoostingClassifier (defaults, random_state 0), label = the stock's forward return beats
the cross-sectional median over the trade's horizon. Walk-forward: retrained every 1 January on all signal dates
whose label had fully matured at least 5 trading days before that January (embargo). First test year 2019.
Trades: signal at the close of t, ENTRY AT THE NEXT DAY'S CLOSE (no trading on the close that made the signal),
exits on closes only. A stock that stops trading is sold at its last close. Cost 0.25% per side (also shown at
0.10%). Every trade is compared with SPY over the same entry..exit days.

Variants (K = 4, Bonferroni x4):
  V1 weekly: every Friday, the top decile by score, equal weight, out at the next week's entry day.
  V2 every 4 weeks: top 20 names, fixed 20 trading days.
  V3 every 4 weeks: top 20, stop at -7% (close), trailing stop 15% below the highest close, at most 60 days.
  V4 every 4 weeks: top 20, stop at -7%, no target, let winners run up to 60 days.
Same rules on the whole eligible universe picked at random (seed 0, same count) are reported as the baseline
the model must beat, so an exit rule that works on anything is not credited to the model.
Unit of evidence: the cohort (each signal date's set of trades), compared with SPY over each trade's own days.
Edge = the average cohort excess over SPY after 0.25% costs is above zero with a 90% block-bootstrap interval
(blocks of 3 cohorts) whose lower end is above 0 after Bonferroni (p < 0.05/4), AND it beats the random
baseline with the same exits, AND it is positive in the last holdout 2024-01..2026-11 on its own.
No edge = no variant passes. Unclear = a variant passes on the full test but not on the holdout, or the other
way round. AMENDED 2026-12-19 ~20:10 UTC, before the real run (run 50534164936), after a dry run on SYNTHETIC random data only (no real result seen):
"passes on the holdout" for the other-way-round case means the holdout cohorts alone have bootstrap p < 0.05,
because a positive holdout mean alone happens by chance half the time, AND the model also beats the random
baseline in the holdout (p < 0.05), because a short holdout's excess over SPY is mostly one market path. Reported per variant: trades, win rate, average win, average loss, profit factor, expectancy per
trade, total compounded, max drawdown of the cohort curve, cohorts, and the same for the random baseline and SPY.
Writes out/ai_daily_edge.json; prints RESULT_JSON.

FOLLOW-UP PRE-REGISTERED 2026-12-19 20:20 UTC (owner's "כן, להריץ"), after the first run (50534164936) showed no
edge and that random picks from the wide universe lag SPY: --top 500 (or env UNIVERSE_TOP=500) limits each signal date's universe
to the 500 names with the highest 20-day median dollar volume (point in time, among the eligible ones); the model
is retrained on that universe only and the random baseline draws from it too. Everything else unchanged. Because
this reuses the same history, Bonferroni counts all 8 tests (K = 8), not 4.
"""
import json
import os
import subprocess
import sys
import zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy", "scikit-learn"],
               check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ART_RUN = "49658805646"
COST = 0.0025
COST_LOW = 0.0010
TEST_FROM = 2019
HOLDOUT_FROM = "2024-01-01"
TOP = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else int(os.environ.get("UNIVERSE_TOP", "0"))
K = 8 if TOP else 4
BOOT = 3000


def load_daily():
    path = os.environ.get("US_DAILY_PARQUET")
    if not path:
        repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
        lst = json.loads(subprocess.check_output(
            ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
             f"https://api.github.com/repos/{repo}/actions/runs/{ART_RUN}/artifacts"]))
        aid = [a for a in lst["artifacts"] if a["name"] == "data-sources-output"][0]["id"]
        subprocess.check_call(["curl", "-sSL", "-o", "/tmp/ds.zip", "-H", f"Authorization: Bearer {tok}",
                               f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
        with zipfile.ZipFile("/tmp/ds.zip") as z:
            z.extract("us_daily.parquet", "/tmp")
        path = "/tmp/us_daily.parquet"
    d = pd.read_parquet(path, columns=["date", "symbol", "close_split", "close_raw", "volume"])
    d["date"] = pd.to_datetime(d["date"])
    if getattr(d["date"].dt, "tz", None) is not None:
        d["date"] = d["date"].dt.tz_localize(None)
    d["date"] = d["date"].dt.normalize()
    d = d.drop_duplicates(["date", "symbol"], keep="last")
    # names that never reach the universe cannot be picked: drop them up front (memory), SPY always kept
    dv = d["close_raw"] * d["volume"]
    ok = d.assign(dv=dv).groupby("symbol").agg(px=("close_raw", "max"), dv=("dv", "max"))
    min_dv = float(os.environ.get("PREFILTER_DV", "20e6"))   # blindspot.py lowers it to study thinner names
    keep = set(ok.index[(ok["px"] >= 5) & (ok["dv"] >= min_dv)]) | {"SPY"}
    d = d[d["symbol"].isin(keep)]
    for c in ("close_split", "close_raw", "volume"):
        d[c] = d[c].astype("float32")
    print(f"rows {len(d)} symbols {d['symbol'].nunique()}", flush=True)
    return d


def spy_closes(index, C=None):
    if C is not None and "SPY" in C.columns and C["SPY"].notna().mean() > 0.95:
        print("SPY from the dataset", flush=True)
        return C["SPY"].astype(float).reindex(index).ffill()
    from datetime import date
    from tradinglab.data.providers import YahooProvider
    s = YahooProvider().daily("SPY", date(2015, 12, 1), date(2026, 12, 18)).bars
    ser = pd.Series({pd.Timestamp(b.time.date()): b.close for b in s})
    return ser.reindex(index).ffill()


def features(C, R, V):
    """C split closes, R raw closes, V volumes: wide frames (dates x symbols). Point in time: rolling windows end at t."""
    ret = C.pct_change(fill_method=None)
    dv = (R * V)
    med_dv = dv.rolling(20, min_periods=15).median()
    f = {
        "r5": C / C.shift(5) - 1, "r20": C / C.shift(20) - 1, "r60": C / C.shift(60) - 1, "r120": C / C.shift(120) - 1,
        "mom12_1": C.shift(21) / C.shift(252) - 1,
        "vol20": ret.rolling(20, min_periods=15).std(), "vol60": ret.rolling(60, min_periods=40).std(),
        "dist_hi": C / C.rolling(252, min_periods=120).max() - 1,
        "ldv": np.log10(med_dv.clip(lower=1)), "vratio": V / V.rolling(20, min_periods=15).median(),
    }
    f["rev"] = f["r5"] - f["r20"]
    elig = (R >= 5) & (med_dv >= 20e6)
    return f, elig


def panel(f, elig, dates):
    rows = []
    for t in dates:
        e = elig.loc[t]
        syms = e.index[e.values]
        if len(syms) < 50:
            continue
        if TOP:
            syms = f["ldv"].loc[t, syms].dropna().nlargest(TOP).index
        x = pd.DataFrame({k: v.loc[t, syms] for k, v in f.items()})
        x = x.dropna()
        if len(x) < 50:
            continue
        x = x.rank(pct=True)
        x["date"], x["symbol"] = t, x.index
        rows.append(x.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def fwd(C, t_idx, h):
    """Return from the close of t+1 to the close of t+1+h (or the last close before the stock stops)."""
    a = C.iloc[t_idx + 1] if t_idx + 1 < len(C) else None
    j = min(t_idx + 1 + h, len(C) - 1)
    b = C.iloc[t_idx + 1:j + 1].ffill().iloc[-1]
    return b / a - 1


def sim_trade(px, rule):
    """px: closes from the entry day on (entry = px[0]). Returns (gross return, days held)."""
    px = px[~np.isnan(px)]
    if len(px) < 2:
        return 0.0, 0
    kind, hold, stop, trail = rule
    peak = px[0]
    last = min(len(px) - 1, hold)
    for i in range(1, last + 1):
        p = px[i]
        peak = max(peak, p)
        if stop and p <= px[0] * (1 + stop):
            return p / px[0] - 1, i
        if trail and p <= peak * (1 - trail):
            return p / px[0] - 1, i
    return px[last] / px[0] - 1, last


RULES = {"V2": ("fixed", 20, None, None), "V3": ("stop_trail", 60, -0.07, 0.15), "V4": ("stop_run", 60, -0.07, None)}


def trade_stats(rets):
    r = np.asarray(rets)
    if not len(r):
        return {}
    w, l = r[r > 0], r[r <= 0]
    return dict(trades=len(r), win_rate=round(float(len(w) / len(r)), 3),
                avg_win=round(float(w.mean()), 4) if len(w) else None, avg_loss=round(float(l.mean()), 4) if len(l) else None,
                profit_factor=round(float(w.sum() / -l.sum()), 3) if len(l) and l.sum() < 0 else None,
                expectancy=round(float(r.mean()), 4))


def curve_stats(c):
    c = np.asarray(c)
    eq = np.cumprod(1 + c)
    dd = float((eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else 0.0
    return dict(cohorts=len(c), total=round(float(eq[-1] - 1), 4) if len(eq) else None, max_drawdown=round(dd, 4),
                mean=round(float(c.mean()), 5) if len(c) else None)


def boot(x, block=3, seed=1):
    x = np.asarray(x)
    if len(x) < 20:
        return None, None
    rng = np.random.default_rng(seed)
    n, means = len(x), []
    for _ in range(BOOT):
        idx = []
        while len(idx) < n:
            s = rng.integers(0, n - block + 1)
            idx += list(range(s, s + block))
        means.append(x[idx[:n]].mean())
    means = np.sort(means)
    p = float((means <= 0).mean())
    return [round(float(means[int(.05 * BOOT)]), 5), round(float(means[int(.95 * BOOT)]), 5)], p


def main():
    d = load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = spy_closes(C.index, C)
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    f, elig = features(C, R, V)
    print("features done", flush=True)
    dates = C.index
    wk = pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max()
    fridays = [t for t in sorted(wk.values) if pd.Timestamp(t).year >= 2017 and t != dates[-1]]
    fridays = [pd.Timestamp(t) for t in fridays]
    every4 = fridays[::4]
    pos = {t: i for i, t in enumerate(dates)}
    P = panel(f, elig, fridays)
    del f
    print(f"panel {len(P)} rows, {P['date'].nunique()} dates", flush=True)
    feats = [c for c in P.columns if c not in ("date", "symbol")]
    from sklearn.ensemble import HistGradientBoostingClassifier

    for h in (5, 20):                                 # label: beats the median of that date's eligible names
        ys = []
        for t, g in P.groupby("date"):
            i = pos[t]
            if i + 1 + h >= len(dates):
                ys.append(pd.Series(np.nan, index=g.index))
                continue
            r = fwd(C, i, h).reindex(g["symbol"].values).values
            med = np.nanmedian(r) if np.isfinite(r).any() else np.nan
            ys.append(pd.Series(np.where(np.isnan(r), np.nan, (r > med).astype(float)), index=g.index))
        P[f"y{h}"] = pd.concat(ys).reindex(P.index)
    scores = {}
    for h in (5, 20):
        sc = []
        for yr in range(TEST_FROM, 2027):
            jan = pd.Timestamp(f"{yr}-01-01")
            cut_i = max(0, dates.searchsorted(jan) - 5 - h)
            train = P[(P["date"] <= dates[cut_i]) & P[f"y{h}"].notna()]
            test = P[(P["date"] >= jan) & (P["date"] < pd.Timestamp(f"{yr + 1}-01-01"))]
            if len(train) < 5000 or not len(test):
                continue
            m = HistGradientBoostingClassifier(random_state=0).fit(train[feats], train[f"y{h}"].astype(int))
            t2 = test[["date", "symbol"]].copy()
            t2["score"] = m.predict_proba(test[feats])[:, 1]
            sc.append(t2)
        scores[h] = pd.concat(sc, ignore_index=True)
    res = {}
    rng = np.random.default_rng(0)
    Cv = C.values
    spyv = spy.values

    def spy_ret(i0, i1):
        return spyv[i1] / spyv[i0] - 1

    # V1 weekly top decile
    s5 = scores[5]
    coh, coh_rand, trades, trades_rand, dts = [], [], [], [], []
    raw1, spy1 = [], []
    for t, g in s5.groupby("date"):
        i = pos[t]
        if t not in fridays or i + 6 >= len(dates):
            continue
        nxt = fridays[fridays.index(t) + 1] if fridays.index(t) + 1 < len(fridays) else None
        if nxt is None:
            continue
        i0, i1 = i + 1, pos[nxt] + 1
        if i1 >= len(dates):
            continue
        k = max(1, len(g) // 10)
        top = g.nlargest(k, "score")["symbol"]
        rnd = g["symbol"].sample(k, random_state=int(rng.integers(1e9)))
        for lst, cl, tl in ((top, coh, trades), (rnd, coh_rand, trades_rand)):
            cols = [C.columns.get_loc(s) for s in lst]
            a = Cv[i0, cols]
            b = pd.DataFrame(Cv[i0:i1 + 1, cols]).ffill().values[-1]
            r = b / a - 1 - 2 * COST
            r = r[~np.isnan(r)]
            tl.extend(r.tolist())
            cl.append(float(r.mean()) - spy_ret(i0, i1) if len(r) else 0.0)
            if cl is coh:
                raw1.append(float(r.mean()) if len(r) else 0.0)
                spy1.append(spy_ret(i0, i1))
        dts.append(str(t.date()))
    res["V1"] = (dts, coh, coh_rand, trades, trades_rand, [], raw1, spy1)
    # V2-V4 every 4 weeks, top 20
    s20 = scores[20]
    for v, rule in RULES.items():
        coh, coh_rand, trades, trades_rand, dts, low = [], [], [], [], [], []
        rawc, spyc = [], []
        for t, g in s20.groupby("date"):
            if t not in every4:
                continue
            i0 = pos[t] + 1
            if i0 + 2 >= len(dates):
                continue
            top = g.nlargest(20, "score")["symbol"]
            rnd = g["symbol"].sample(min(20, len(g)), random_state=int(rng.integers(1e9)))
            for lst, cl, tl, is_top in ((top, coh, trades, True), (rnd, coh_rand, trades_rand, False)):
                ex, nets, spys = [], [], []
                for s in lst:
                    j = C.columns.get_loc(s)
                    px = Cv[i0:i0 + rule[1] + 1, j]
                    gr, n = sim_trade(px, rule)
                    i1 = min(i0 + max(n, 1), len(dates) - 1)
                    net = gr - 2 * COST
                    tl.append(net)
                    nets.append(net)
                    spys.append(spy_ret(i0, i1))
                    ex.append(net - spy_ret(i0, i1))
                    if is_top:
                        low.append(gr - 2 * COST_LOW - spy_ret(i0, i1))
                cl.append(float(np.mean(ex)) if ex else 0.0)
                if is_top:
                    rawc.append(float(np.mean(nets)) if nets else 0.0)
                    spyc.append(float(np.mean(spys)) if spys else 0.0)
            dts.append(str(t.date()))
        res[v] = (dts, coh, coh_rand, trades, trades_rand, low, rawc, spyc)
    doc = dict(registered="2026-12-19T20:10Z", universe_top=TOP, k=K, cost_per_side=COST, test_from=TEST_FROM, holdout_from=HOLDOUT_FROM,
               variants={})
    passed = []
    for v, val in res.items():
        dts, coh, coh_rand, trades, trades_rand = val[:5]
        assert len(dts) == len(coh)
        coh, coh_rand = np.array(coh), np.array(coh_rand)
        ci, p = boot(coh)
        ho = np.array([c for c, t in zip(coh, dts) if t >= HOLDOUT_FROM])
        diff = coh - coh_rand
        ci_d, p_d = boot(diff, seed=2)
        p_b = min(1.0, p * K) if p is not None else None
        ok_full = bool(p_b is not None and p_b < 0.05 and ci[0] > 0)
        ok_model = bool(p_d is not None and min(1.0, p_d * K) < 0.05)
        ok_hold = bool(len(ho) and ho.mean() > 0)
        _, p_ho = boot(ho, seed=3)
        ho_d = np.array([c for c, t in zip(diff, dts) if t >= HOLDOUT_FROM])
        _, p_hod = boot(ho_d, seed=4)
        sig_hold = bool(p_ho is not None and p_ho < 0.05 and p_hod is not None and p_hod < 0.05)
        verdict = "edge" if ok_full and ok_model and ok_hold else ("unclear" if ok_full or sig_hold else "no_edge")
        if verdict == "edge":
            passed.append(v)
        doc["variants"][v] = dict(
            trades_model=trade_stats(trades), trades_random=trade_stats(trades_rand),
            excess_vs_spy=curve_stats(coh), excess_random=curve_stats(coh_rand),
            ci90_excess=ci, p=p, p_bonf=p_b, model_minus_random_ci90=ci_d, model_minus_random_p=p_d,
            holdout_mean_excess=round(float(ho.mean()), 5) if len(ho) else None, holdout_cohorts=len(ho),
            holdout_p=p_ho, holdout_model_minus_random_p=p_hod,
            excess_at_low_cost=round(float(np.mean(val[5])), 5) if len(val) > 5 and val[5] else None,
            model_curve=curve_stats(val[6]), spy_same_days=curve_stats(val[7]),
            holdout_model_curve=curve_stats([c for c, t in zip(val[6], dts) if t >= HOLDOUT_FROM]),
            holdout_spy_same_days=curve_stats([c for c, t in zip(val[7], dts) if t >= HOLDOUT_FROM]),
            verdict=verdict)
    spy_total = float(spy.loc[pd.Timestamp(f"{TEST_FROM}-01-01"):].iloc[-1] / spy.loc[pd.Timestamp(f"{TEST_FROM}-01-01"):].iloc[0] - 1)
    doc["spy_total_test"] = round(spy_total, 4)
    doc["verdict"] = "edge" if passed else ("unclear" if any(v["verdict"] == "unclear" for v in doc["variants"].values()) else "no_edge")
    doc["passed"] = passed
    os.makedirs("out", exist_ok=True)
    with open(f"out/ai_daily_edge{'_top' + str(TOP) if TOP else ''}.json", "w") as fh:
        json.dump(doc, fh, indent=1)
    print("RESULT_JSON " + json.dumps(doc))


if __name__ == "__main__":
    main()
