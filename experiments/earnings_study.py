"""Does a stock keep moving after a strong earnings report? (post-earnings drift; owner 20.12 "קודם הדוחות").

PRE-REGISTERED 2026-12-20 ~01:05 UTC, before any earnings result was seen.
Events: SEC 8-K item 2.02 (earnings release) per symbol, from earnings_fetch.py. Day 0 = the first trading day whose
close can reflect it (accepted at or after 16:00 New York, or on a non-trading day -> the next trading day).
Reaction (EAR) = close(day0+1) / close(day0-1) - 1 minus SPY over the same two days. Entry at the close of day0+1,
when the reaction is known. Universe as before: price >= $5 and 20-day median dollar volume >= $20M at day0-1.
Cost 0.10% per side. Holding: 60 trading days (primary), 20 (reported, not tested).
Surprise (SUE): quarterly EPS (XBRL, first filing) minus the same quarter a year earlier, divided by the standard
deviation of the previous 8 such changes (at least 4); matched to the 8-K whose date is 0-100 days after the quarter
end. Note: the XBRL number is filed with the 10-Q a few weeks after the 8-K; it equals the press-release EPS in almost
all cases, so this is near point in time, not strictly.
Thresholds are point in time: the 90th / 67th percentile of all events in the previous 90 calendar days.
  P1 strong reaction : EAR >= 90th percentile.
  P2 strong surprise : SUE >= 90th percentile.
  P3 both            : EAR and SUE both >= 67th percentile.
Baseline: for each week, 20 random liquid stocks (not tied to earnings) entered on the same days, same holding.
Test: weekly mean difference (method - random), 3-week block bootstrap, Bonferroni x3, per period 2016-2018
(information), 2019-2022, 2023-2026. PASS: p_bonf < 0.05, positive difference and positive net in BOTH 2019-2022
and 2023-2026. Also: drift curve (average excess over SPY, days 1-60) for top and bottom deciles of EAR and SUE,
and the 10-position portfolio for P1.
AMENDED 2026-12-20 01:15 UTC, before the run, after seeing only the coverage counts (no returns): SEC ticker mapping
covers current tickers, so 24 of ~3,400 delisted names have events. To compare survivors with survivors, the random
baseline is drawn only from symbols that have earnings data.
Usage: earnings_study.py --earn-run RUN_ID. Writes out/earnings_study.json; prints ES_JSON lines.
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

COST, H = 0.001, 60
OUT = {}
ARGS = sys.argv[1:]
PERIODS = (("2016_2018", 2016, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/earnings_study.json", "w"), indent=1)
    print("ES_JSON " + json.dumps({k: v}), flush=True)


def fetch(run_id, dest="/tmp/earn"):
    if os.environ.get("LOCAL_DIR"):
        return os.environ["LOCAL_DIR"]
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == "data-sources-output"][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/earn.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile("/tmp/earn.zip") as z:
        z.extractall(dest)
    return dest


def rolling_pct(df, col, q):
    """Per event: the q-quantile of `col` over events in the previous 90 calendar days (strictly before its day)."""
    s = df[["d0", col]].dropna().sort_values("d0")
    days = s["d0"].values
    vals = s[col].values
    out = pd.Series(np.nan, index=s.index)
    lo = 0
    for k in range(len(s)):
        while days[lo] < days[k] - np.timedelta64(90, "D"):
            lo += 1
        hi = np.searchsorted(days, days[k], side="left")
        if hi - lo >= 100:
            out.iloc[k] = np.quantile(vals[lo:hi], q)
    return out.reindex(df.index)


def main():
    src = fetch(ARGS[ARGS.index("--earn-run") + 1])
    ek = pd.read_parquet(os.path.join(src, "earnings_8k.parquet"))
    eps = pd.read_parquet(os.path.join(src, "eps_quarterly.parquet"))
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    spy = E.spy_closes(C.index, C)
    r0 = C.pct_change(fill_method=None)
    C = C.mask((r0 > 0.75) | (r0 < -0.75))
    U = ((R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)).shift(1).fillna(False)
    dates = C.index
    n = len(dates)
    col = {s: k for k, s in enumerate(C.columns)}
    Cv, Uv, S = C.values, U.values, spy.values
    # day 0
    acc = ek["accepted_utc"].dt.tz_convert("America/New_York")
    after = (acc.dt.hour >= 16) | acc.isna()
    base = ek["filed"].values.astype("datetime64[ns]")
    pos = dates.searchsorted(base)                                     # first trading day >= filing date
    same_day_ok = (pos < n) & (dates[np.minimum(pos, n - 1)] == ek["filed"].values) & ~after.values
    i0 = np.where(same_day_ok, pos, np.where((pos < n) & (dates[np.minimum(pos, n - 1)] == ek["filed"].values), pos + 1, pos))
    ek = ek.assign(i0=i0)
    ek = ek[(ek["i0"] >= 21) & (ek["i0"] + 2 < n) & ek["symbol"].isin(col)].copy()
    ek["j"] = ek["symbol"].map(col)
    ii, jj = ek["i0"].values, ek["j"].values
    ek["d0"] = dates[ii]
    ek["liq"] = Uv[ii, jj]
    ek["ear"] = (Cv[ii + 1, jj] / Cv[ii - 1, jj] - 1) - (S[ii + 1] / S[ii - 1] - 1)
    ek = ek[ek["liq"] & ek["ear"].notna()].drop_duplicates(["symbol", "i0"])
    # SUE
    eps = eps.copy()
    eps["yq"] = eps["frame"].str[2:6].astype(int) * 4 + eps["frame"].str[-1].astype(int)
    eps = eps.sort_values(["cik", "yq"])
    prev = eps.set_index(["cik", "yq"])["eps"]
    eps["diff4"] = eps["eps"].values - prev.reindex(list(zip(eps["cik"], eps["yq"] - 4))).values
    eps["sd8"] = eps.groupby("cik")["diff4"].transform(lambda x: x.shift(1).rolling(8, min_periods=4).std())
    eps["sue"] = eps["diff4"] / eps["sd8"].replace(0, np.nan)
    eps["end"] = pd.to_datetime(eps["end"])
    m = ek[["cik", "d0"]].reset_index().merge(eps[["cik", "end", "sue"]].dropna(), on="cik")
    m = m[(m["d0"] - m["end"]).dt.days.between(0, 100)].sort_values("end").drop_duplicates("index", keep="last")
    ek["sue"] = m.set_index("index")["sue"].reindex(ek.index)
    emit("events", dict(events=int(len(ek)), symbols=int(ek["symbol"].nunique()), with_sue=int(ek["sue"].notna().sum()),
                        per_year={str(k): int(v) for k, v in ek["d0"].dt.year.value_counts().sort_index().items()}))

    # outcomes: entry close of day0+1, hold 60 / 20, also SPY over the same days for the drift curve
    def outcome(i_e, j, h):
        x = i_e + h
        seg = Cv[i_e:min(x, n - 1) + 1, j]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 2:
            return np.nan
        return seg[-1] / seg[0] - 1 - 2 * COST

    ek["ie"] = ek["i0"] + 1
    ek = ek[ek["ie"] + 5 < n]
    ek["net60"] = [outcome(i, j, H) for i, j in zip(ek["ie"], ek["j"])]
    ek["net20"] = [outcome(i, j, 20) for i, j in zip(ek["ie"], ek["j"])]
    ek["wk"] = ek["d0"].dt.to_period("W")
    ek["yr"] = ek["d0"].dt.year
    ek["ear90"] = rolling_pct(ek, "ear", 0.9)
    ek["ear67"] = rolling_pct(ek, "ear", 0.67)
    ek["sue90"] = rolling_pct(ek, "sue", 0.9)
    ek["sue67"] = rolling_pct(ek, "sue", 0.67)
    sel = {"P1": ek[ek["ear"] >= ek["ear90"]], "P2": ek[ek["sue"] >= ek["sue90"]],
           "P3": ek[(ek["ear"] >= ek["ear67"]) & (ek["sue"] >= ek["sue67"])]}
    # random liquid stocks entered on the same days as the method's entries, 20 per week
    rng = np.random.default_rng(3)
    has_earn = np.zeros(len(col), dtype=bool)
    has_earn[ek["j"].unique()] = True
    ent_days = sorted(set(ek["ie"].values))
    rows = []
    for ie in ent_days:
        ok = np.where(Uv[ie - 1] & has_earn)[0]
        if len(ok) == 0:
            continue
        for j in rng.choice(ok, size=min(4, len(ok)), replace=False):
            rows.append((ie, j))
    rnd = pd.DataFrame(rows, columns=["ie", "j"])
    rnd["d0"] = dates[rnd["ie"].values - 1]
    rnd["wk"], rnd["yr"] = rnd["d0"].dt.to_period("W"), rnd["d0"].dt.year
    rnd["net60"] = [outcome(i, j, H) for i, j in zip(rnd["ie"], rnd["j"])]
    rnd["net20"] = [outcome(i, j, 20) for i, j in zip(rnd["ie"], rnd["j"])]
    rnd = rnd.dropna(subset=["net60"]).sample(frac=1.0, random_state=1).groupby("wk").head(20)

    def st(r):
        r = r[~np.isnan(r)]
        return dict(n=int(len(r)), net=round(float(r.mean()), 4), win=round(float((r > 0).mean()), 3),
                    big10=round(float((r >= 0.10).mean()), 3), loss10=round(float((r <= -0.10).mean()), 3)) if len(r) else {}

    emit("all_events", {pn: dict(h60=st(ek[(ek["yr"] >= lo) & (ek["yr"] <= hi)]["net60"].values),
                                 random_h60=st(rnd[(rnd["yr"] >= lo) & (rnd["yr"] <= hi)]["net60"].values))
                        for pn, lo, hi in PERIODS})
    for name, s in sel.items():
        s = s.dropna(subset=["net60"]).sort_values("ear", ascending=False).groupby("wk").head(20)
        res = {}
        for pn, lo, hi in PERIODS:
            a, b = s[(s["yr"] >= lo) & (s["yr"] <= hi)], rnd[(rnd["yr"] >= lo) & (rnd["yr"] <= hi)]
            diff = (a.groupby("wk")["net60"].mean() - b.groupby("wk")["net60"].mean()).dropna().values
            ci, p = E.boot(diff, block=3, seed=17)
            res[pn] = dict(h60=st(a["net60"].values), h20=st(a["net20"].values), random_h60=st(b["net60"].values),
                           weekly_diff=round(float(diff.mean()), 4) if len(diff) else None, weeks=int(len(diff)),
                           ci90=ci, p=p, p_bonf=min(1.0, p * 3) if p is not None else None)
        res["passes"] = all(res[pp]["p_bonf"] is not None and res[pp]["p_bonf"] < 0.05 and res[pp]["weekly_diff"] > 0
                            and res[pp]["h60"].get("net", -1) > 0 for pp in ("2019_2022", "2023_2026"))
        emit(name, res)
    # drift curves (excess over SPY), deciles by point-in-time thresholds
    ek["ear10"] = rolling_pct(ek, "ear", 0.1)
    ek["sue10"] = rolling_pct(ek, "sue", 0.1)
    curves = {}
    for name, s in (("ear_top", ek[ek["ear"] >= ek["ear90"]]), ("ear_bottom", ek[ek["ear"] <= ek["ear10"]]),
                    ("sue_top", ek[ek["sue"] >= ek["sue90"]]), ("sue_bottom", ek[ek["sue"] <= ek["sue10"]]), ("all", ek)):
        pts = {}
        for h in (1, 5, 10, 20, 40, 60):
            v = []
            for i, j in zip(s["ie"].values, s["j"].values):
                if i + h < n and not np.isnan(Cv[i + h, j]) and not np.isnan(Cv[i, j]):
                    v.append(Cv[i + h, j] / Cv[i, j] - S[i + h] / S[i])
            pts[str(h)] = round(float(np.mean(v)), 4) if v else None
        curves[name] = pts
    emit("drift_excess_over_spy", curves)
    # 10-position portfolio for P1 (ranked by reaction), hold 60 days
    p1 = sel["P1"].dropna(subset=["net60"])
    by_day = {}
    for ie, j, ear in p1[["ie", "j", "ear"]].itertuples(index=False):
        by_day.setdefault(int(ie), []).append((ear, int(j)))
    eq, cash, posl = [], 1.0, []
    for i in range(n):
        keep = []
        for p in posl:
            if p[3] <= i:
                px = Cv[i, p[0]]
                cash += p[2] * ((px / p[1]) if not np.isnan(px) else 1.0) * (1 - COST)
            else:
                keep.append(p)
        posl = keep
        val = cash + sum(p[2] * (Cv[i, p[0]] / p[1] if not np.isnan(Cv[i, p[0]]) else 1.0) for p in posl)
        eq.append(val)
        for ear, j in sorted(by_day.get(i, []), reverse=True):
            if len(posl) >= 10 or any(p[0] == j for p in posl) or np.isnan(Cv[i, j]):
                continue
            alloc = min(cash, 0.10 * val)
            if alloc <= 0:
                break
            cash -= alloc
            posl.append((j, Cv[i, j], alloc * (1 - COST), i + H))
    s = pd.Series(eq, index=dates)
    port = {}
    for pn, lo, hi in PERIODS:
        x = s[(s.index.year >= lo) & (s.index.year <= hi)]
        sp = spy[(spy.index.year >= lo) & (spy.index.year <= hi)]
        yrs = (x.index[-1] - x.index[0]).days / 365.25
        port[pn] = dict(yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1), 4),
                        max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                        spy_yearly=round(float((sp.iloc[-1] / sp.iloc[0]) ** (1 / yrs) - 1), 4),
                        spy_max_drawdown=round(float((sp / sp.cummax() - 1).min()), 4))
    emit("portfolio_P1", port)
    print("ES_DONE")


if __name__ == "__main__":
    main()
