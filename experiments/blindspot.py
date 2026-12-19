"""Blind-spot review (owner 19.12: "בטוח יש משהו שאתה מפספס"). Simple fixed rules, nothing fitted, so the whole
2016..2026 span is out of sample for them; each rule is also shown per half (2016-2020 / 2021-2026) and per year.

PRE-REGISTERED 2026-12-20 00:00 UTC, before any run.
1. The test itself: every rule is shown at 0.05%, 0.10% and 0.25% cost per side. 0.25% (used so far) is harsh for
   names trading $20M+ a day at a commission-free broker; 0.05-0.10% is the realistic range there. Our data has
   closes only, so entries are at a later close (never the close that made the signal).
2. Less efficient corners: each New York rule on (a) the usual universe ($5+, $20M+ median dollar volume), (b) the
   least-traded third of it, (c) thinner names $5+ with $2M..$20M a day (costs 0.25/0.50% shown for those);
   and Tel Aviv separately (TA-125 members with Yahoo history, survivors only: optimistic before ~2020).
3. Effects not run before (long only, entry at the next close after the signal day):
   R1 weekly losers: every Friday the 20 worst 5-day returns, out after 5 days.
   R2 crash bounce: a close down >= 8% on the day on >= 2x volume; out after 5 days.
   D1 news-day drift: a close up >= 8% on >= 3x volume (a news day); out after 20 days.
   S1 turn of month: hold the equal-weight universe from the last trading day's close of a month to the 3rd day.
   S2 pre-holiday: hold from the close two days before an NYSE holiday to the close before it.
4. Exits for R1/R2/D1: fixed days as above, versus stop -7% + trailing 10% (<= 20 days), chosen on 2016-2020 only
   and then reported on 2021-2026 (the choice cannot see the later years).
A rule "looks real" only if net per trade > 0 at 0.10% cost in BOTH halves, with >= 20 separate weeks of trades in
each half, AND beats the same days' average of the whole universe (so a rule is not credited for the market rising).
Writes out/blindspot.json; prints BS_JSON lines.
"""
import io
import json
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("UNIVERSE_TOP", "0")
os.environ.setdefault("PREFILTER_DV", "2e6")             # keep the thinner names too
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COSTS = (0.0005, 0.001, 0.0025)
OUT = {}
TA_ART = "17335263289"


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/blindspot.json", "w"), indent=1)
    print("BS_JSON " + json.dumps({k: v}), flush=True)


def stats(tr, costs=COSTS):
    """tr: DataFrame with entry (Timestamp), gross, base (universe mean same days)."""
    if tr is None or not len(tr):
        return {}
    out = dict(trades=int(len(tr)), weeks=int(tr["entry"].dt.to_period("W").nunique()),
               win_rate=round(float((tr["gross"] - 2 * 0.001 > 0).mean()), 3),
               universe_same_days=round(float(tr["base"].mean()), 4))
    for c in costs:
        out[f"net_{c:.4f}"] = round(float((tr["gross"] - 2 * c).mean()), 4)
    out["beats_universe_gross"] = round(float((tr["gross"] - tr["base"]).mean()), 4)
    return out


def verdict(tr):
    if not len(tr):
        return dict(all={}, looks_real=False)
    a = tr[tr["entry"].dt.year <= 2020]
    b = tr[tr["entry"].dt.year >= 2021]
    ok = all(len(x) and x["entry"].dt.to_period("W").nunique() >= 20 and (x["gross"] - 0.002).mean() > 0
             and (x["gross"] - x["base"]).mean() > 0 for x in (a, b))
    return dict(all=stats(tr), h2016_2020=stats(a), h2021_2026=stats(b),
                per_year={str(y): round(float((g["gross"] - 0.002).mean()), 4) for y, g in tr.groupby(tr["entry"].dt.year)},
                looks_real=bool(ok))


def trades_fixed(C, base_fwd, sig, hold):
    """sig: boolean DataFrame (dates x symbols) of signal days. Entry at the next close, out `hold` closes later
    (or the last close if the stock stops). base_fwd[h]: universe mean of the same forward return."""
    Cv = C.values
    n = len(C.index)
    ii, jj = np.where(sig.values)
    rows = []
    for i, j in zip(ii, jj):
        i0 = i + 1
        if i0 + 1 >= n or np.isnan(Cv[i0, j]):
            continue
        i1 = min(i0 + hold, n - 1)
        seg = Cv[i0:i1 + 1, j]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 2:
            continue
        rows.append((C.index[i0], seg[-1] / seg[0] - 1, base_fwd.iat[i0] if i0 < len(base_fwd) else np.nan))
    return _df(rows)


def _df(rows):
    df = pd.DataFrame(rows, columns=["entry", "gross", "base"]).dropna()
    df["entry"] = pd.to_datetime(df["entry"])
    return df


def trades_trail(C, sig, base_fwd):
    Cv = C.values
    n = len(C.index)
    ii, jj = np.where(sig.values)
    rows = []
    for i, j in zip(ii, jj):
        i0 = i + 1
        if i0 + 1 >= n or np.isnan(Cv[i0, j]):
            continue
        gr, k = E.sim_trade(Cv[i0:i0 + 21, j], ("stop_trail", 20, -0.07, 0.10))
        rows.append((C.index[i0], gr, base_fwd.iat[i0]))
    return _df(rows)


def run_market(tag, C, R, V, universe, big_cost=False):
    ret = C.pct_change(fill_method=None)
    medv = V.rolling(20, min_periods=15).median()
    U = universe
    uni_ret = {h: (C.shift(-h) / C - 1).where(U.shift(1, fill_value=False)).mean(axis=1) for h in (5, 20)}
    dates = C.index
    fri = pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max().values
    is_fri = pd.Series(dates.isin(fri), index=dates)
    r5 = (C / C.shift(5) - 1).where(U)
    rank = r5.rank(axis=1, method="first")
    R1 = (rank <= 20) & is_fri.values[:, None]
    big = V >= 2 * medv
    R2 = (ret <= -0.08) & big & U
    D1 = (ret >= 0.08) & (V >= 3 * medv) & U
    res = {}
    for name, sig, h in (("R1_weekly_losers", R1, 5), ("R2_crash_bounce", R2, 5), ("D1_news_day_drift", D1, 20)):
        fx = trades_fixed(C, uni_ret[h], sig, h)
        tl = trades_trail(C, sig, uni_ret[20])
        early = {"fixed": (fx[fx["entry"].dt.year <= 2020]["gross"] - 0.002).mean() if len(fx) else -9,
                 "trail": (tl[tl["entry"].dt.year <= 2020]["gross"] - 0.002).mean() if len(tl) else -9}
        pick = max(early, key=early.get)
        chosen = fx if pick == "fixed" else tl
        res[name] = dict(fixed=verdict(fx), trail=verdict(tl), exit_chosen_on_2016_2020=pick,
                         chosen_2021_2026=stats(chosen[chosen["entry"].dt.year >= 2021]))
        emit(f"{tag}:{name}", res[name])
    return res


def seasonal(C, U):
    from tradinglab.core import calendar as cal
    dates = C.index
    eq = (C.pct_change(fill_method=None).where(U.shift(1, fill_value=False))).mean(axis=1)
    month = pd.Series(dates.to_period("M"), index=dates)
    tom = pd.Series(False, index=dates)
    for m, g in pd.Series(dates, index=dates).groupby(month):
        idx = list(g.index)
        tom.loc[idx[:3]] = True                                 # days 1..3 of the month (return earned on them)
    hol = pd.Series(False, index=dates)
    for k, t in enumerate(dates[:-1]):
        nxt = dates[k + 1]
        gap = [t + pd.Timedelta(days=d) for d in range(1, (nxt - t).days)]
        if any(g.weekday() < 5 and not cal.is_trading_day(g.date()) for g in gap):
            hol.iloc[k] = True                                  # the last trading day before a holiday
    out = {}
    for name, mask in (("S1_turn_of_month_days_1_3", tom), ("S2_day_before_holiday", hol)):
        a, b = eq[mask].dropna(), eq[~mask].dropna()
        out[name] = dict(days=int(len(a)), mean_day=round(float(a.mean()), 5), other_days=round(float(b.mean()), 5),
                         first_half=round(float(a[a.index.year <= 2020].mean()), 5),
                         second_half=round(float(a[a.index.year >= 2021].mean()), 5),
                         net_per_round_trip_0_10=round(float(a.groupby(a.index.to_period("M") if name.startswith("S1") else a.index).sum().mean() - 0.002), 5))
    emit("seasonal", out)


def tel_aviv():
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/ta.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{TA_ART}/zip"])
    with zipfile.ZipFile("/tmp/ta.zip") as z:
        d = pd.read_parquet(io.BytesIO(z.read("tase_all_daily.parquet")))
    d["date"] = pd.to_datetime(d["date"])
    d = d.drop_duplicates(["date", "symbol"])
    C = d.pivot(index="date", columns="symbol", values="close").sort_index()
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    C = C[C.index >= "2016-01-01"]
    V = V.reindex_like(C)
    tv = (C * V / 100).rolling(20, min_periods=15).median()     # Yahoo .TA prices in agorot -> ILS
    U = (tv >= 1e6) & C.notna()
    return C, V, U


def main():
    d = E.load_daily()
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    del d
    for x in (C, R, V):
        if "SPY" in x.columns:
            x.drop(columns="SPY", inplace=True)
    dv = (R * V).rolling(20, min_periods=15).median()
    U_main = (R >= 5) & (dv >= 20e6)
    q = dv.where(U_main).rank(axis=1, pct=True)
    U_low = U_main & (q <= 1 / 3)
    U_thin = (R >= 5) & (dv >= 2e6) & (dv < 20e6)
    run_market("NY_main", C, R, V, U_main)
    run_market("NY_least_traded_third", C, R, V, U_low)
    run_market("NY_thin_2M_20M", C, R, V, U_thin)
    seasonal(C, U_main)
    try:
        Ct, Vt, Ut = tel_aviv()
        run_market("TA_125_survivors", Ct, Ct, Vt, Ut)
    except Exception as e:
        emit("TA_error", str(e)[:200])
    print("BS_DONE")


if __name__ == "__main__":
    main()
