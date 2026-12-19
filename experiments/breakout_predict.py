"""Predict multi-day breakouts BEFORE they happen and ride them (owner 19.12: "המטרה לזהות פריצות כאלו לפני שהם
עומדות לקרות ולעלות על הגל שלהן"; "שיתאמן על נתוני עבר ויבדוק באיזה מקרים הוא צדק"). Goal metric (his): net profit
per trade and per month after costs, low drawdown, winners covering losers. S&P is only a reference line.

PRE-REGISTERED 2026-12-19 23:30 UTC, before any run on real data.
What differs from the earlier breakout work (which lost after costs): that was intraday, minute bars, entry after the
break, out by the close (costs ate a small move). This is multi-day swings on daily closes: the model predicts the
break from the setup before it, holds for weeks with a trailing stop, so one cost pays for a larger move.

Data: survivorship-free US daily set (as experiments/ai_daily_edge.py), 2016..2026-11. Universe at t: raw close >= $5,
20-day median dollar volume >= $20M. Signals every Friday close t; everything uses closes/volumes up to t only.
Breakout (the label) = within the next 10 trading days a close above the highest close of t-59..t, on a day whose
volume is >= 1.5x its 20-day median.
Setup features at t (cross-sectional percentiles per date): 10-day range / 60-day range (squeeze), 20-day stdev /
120-day stdev, 5-day / 50-day volume (dry-up), distance to the 60-day and 252-day highs, 60-day return vs SPY
(relative strength), 5/20/60-day returns, 20-day volatility, dollar volume, share of up-day volume over 20 days. Regime (raw, same for all names): SPY above its 200-day average, SPY 20-day volatility.
Model: HistGradientBoostingClassifier (defaults, random_state 0), retrained every January on labels matured 5 days
before it; test years 2019..2026.
Trades (cost 0.25% per side, entry at a close AFTER the signal, exits on closes):
  B1 anticipate: the 20 highest predicted names, entry at t+1 close. Stop -7%, trailing stop 12% under the highest
     close, at most 40 days.
  B2 confirm: the same 20 names, but only those that then break out within 10 days; entry at the close of the day
     AFTER the breakout day; same exits.
  R1 random: 20 random eligible names, B1 rules.  R2 no model: 20 random names among those that broke out in the
     10 days (same timing as B2), so B2 is judged against breakouts that nobody predicted.
Reported per variant: trades, hit rate (B1: a breakout came within 10 days), false-breakout rate (B2: stopped out
within 10 days of entry), win rate, avg win/loss, profit factor, net per trade, months positive, worst month, net
per month (mean trade x trades that month / 20, i.e. 1/20 of capital per trade), worst run of losses in trade units,
S&P on the same days.
Where the model is right ("באיזה מקרים הוא צדק"): B1 trades of 2019-2022 split by setup (squeeze tercile, volume
dry-up, near 60-day high), regime (SPY over/under its 200-day; SPY volatility high/low), size (dollar volume
tercile) and calendar quarter. RULE fixed now: keep every bucket with >= 100 trades whose net per trade beats the
2019-2022 overall by >= 0.5 point; then 2023-2026 (never used for the choice) trades only inside the kept buckets,
compared with all 2023-2026 B1 trades. That last comparison is the honest answer.
Writes out/breakout_predict.json, prints BRK_JSON checkpoints.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COST = 0.0025
H = 10
RULE = ("stop_trail", 40, -0.07, 0.12)
OUT = {}
FEATS = ["squeeze", "volratio_sd", "dryup", "d_hi60", "d_hi252", "rs60", "r5", "r20", "r60", "vol20", "ldv",
         "upvol"]


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/breakout_predict.json", "w"), indent=1)
    print("BRK_JSON " + json.dumps({k: v}), flush=True)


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
    ret = C.pct_change(fill_method=None)
    hi60 = C.rolling(60, min_periods=40).max()
    hi252 = C.rolling(252, min_periods=120).max()
    medv20 = V.rolling(20, min_periods=15).median()
    dv = (R * V).rolling(20, min_periods=15).median()
    up = (ret > 0).astype(float) * V
    f = {
        "squeeze": (C.rolling(10).max() - C.rolling(10).min()) / (C.rolling(60, min_periods=40).max() - C.rolling(60, min_periods=40).min()),
        "volratio_sd": ret.rolling(20, min_periods=15).std() / ret.rolling(120, min_periods=80).std(),
        "dryup": V.rolling(5).mean() / V.rolling(50, min_periods=35).mean(),
        "d_hi60": C / hi60 - 1, "d_hi252": C / hi252 - 1,
        "rs60": (C / C.shift(60) - 1).sub(spy / spy.shift(60) - 1, axis=0),
        "r5": C / C.shift(5) - 1, "r20": C / C.shift(20) - 1, "r60": C / C.shift(60) - 1,
        "vol20": ret.rolling(20, min_periods=15).std(), "ldv": np.log10(dv.clip(lower=1)),
        "upvol": up.rolling(20, min_periods=15).sum() / V.rolling(20, min_periods=15).sum()
    }
    elig = (R >= 5) & (dv >= 20e6)
    # breakout day b: close above the highest close of the 60 days before it, volume >= 1.5x its 20-day median
    brk = (C > hi60.shift(1)) & (V >= 1.5 * medv20)
    spy200 = spy > spy.rolling(200, min_periods=150).mean()
    spyvol = spy.pct_change().rolling(20).std()
    return C, V, spy, f, elig, brk, hi60, spy200, spyvol


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    C, V, spy, f, elig, brk, hi60, spy200, spyvol = build()
    dates = C.index
    pos = {t: i for i, t in enumerate(dates)}
    wk = pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max()
    fridays = [pd.Timestamp(t) for t in sorted(wk.values) if pd.Timestamp(t).year >= 2017 and pos[pd.Timestamp(t)] + H + 2 < len(dates)]
    Cv, Bv = C.values, brk.values
    rows = []
    for t in fridays:
        i = pos[t]
        e = elig.loc[t]
        syms = e.index[e.values]
        if len(syms) < 100:
            continue
        x = pd.DataFrame({k: v.loc[t, syms] for k, v in f.items()}).dropna()
        if len(x) < 100:
            continue
        raw_dv = x["ldv"].copy()
        sq = x["squeeze"].copy()
        x = x.rank(pct=True)
        cols = [C.columns.get_loc(s) for s in x.index]
        win = Bv[i + 1:i + 1 + H][:, cols]
        x["y"] = win.any(axis=0).astype(float)
        first = np.where(win.any(axis=0), win.argmax(axis=0) + i + 1, -1)
        x["brk_i"] = first
        x["date"], x["symbol"] = t, x.index
        x["raw_ldv"], x["raw_squeeze"] = raw_dv.values, sq.values
        x["spy200"], x["spyvol"] = bool(spy200.loc[t]), float(spyvol.loc[t])
        rows.append(x.reset_index(drop=True))
    P = pd.concat(rows, ignore_index=True)
    del f
    print(f"panel {len(P)} rows, {P['date'].nunique()} Fridays, breakout base rate {P['y'].mean():.3f}", flush=True)
    feats = FEATS + ["spy200", "spyvol"]
    P["spy200"] = P["spy200"].astype(float)
    sc = []
    for yr in range(2019, 2027):
        jan = pd.Timestamp(f"{yr}-01-01")
        cut = dates[max(0, dates.searchsorted(jan) - 5 - H)]
        tr = P[P["date"] <= cut]
        te = P[(P["date"] >= jan) & (P["date"] < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(tr) < 5000 or not len(te):
            continue
        m = HistGradientBoostingClassifier(random_state=0).fit(tr[feats], tr["y"].astype(int))
        t2 = te.copy()
        t2["p"] = m.predict_proba(te[feats])[:, 1]
        sc.append(t2)
    S = pd.concat(sc, ignore_index=True)
    # how well does it see breakouts coming? hit rate of its top 20 vs the base rate, per year
    hits = {}
    for yr, g in S.groupby(S["date"].dt.year):
        top = g.groupby("date", group_keys=False).apply(lambda z: z.nlargest(20, "p"))
        hits[str(yr)] = dict(top20_hit=round(float(top["y"].mean()), 3), base=round(float(g["y"].mean()), 3))
    emit("breakout_hit_rate", hits)
    spyv = spy.values
    col = {s: k for k, s in enumerate(C.columns)}
    rng = np.random.default_rng(0)

    def trade(sym, i0):
        if i0 + 2 >= len(dates):
            return None
        px = Cv[i0:i0 + RULE[1] + 1, col[sym]]
        gr, n = E.sim_trade(px, RULE)
        i1 = min(i0 + max(n, 1), len(dates) - 1)
        return dict(sym=sym, entry=dates[i0], exit=dates[i1], net=gr - 2 * COST, days=n, spy=spyv[i1] / spyv[i0] - 1)

    T = {"B1": [], "B2": [], "R1": [], "R2": []}
    for t, g in S.groupby("date"):
        i = pos[t]
        top = g.nlargest(20, "p")
        for r in top.itertuples():
            tr = trade(r.symbol, i + 1)
            if tr:
                tr.update(y=r.y, squeeze=r.raw_squeeze, dryup=r.dryup, d_hi60=r.d_hi60, ldv=r.raw_ldv,
                          spy200=r.spy200, spyvol=r.spyvol, q=(t.month - 1) // 3 + 1)
                T["B1"].append(tr)
            if r.brk_i >= 0:
                tr = trade(r.symbol, int(r.brk_i) + 1)
                if tr:
                    T["B2"].append(tr)
        for s in g["symbol"].sample(min(20, len(g)), random_state=int(rng.integers(1e9))):
            tr = trade(s, i + 1)
            if tr:
                T["R1"].append(tr)
        b = g[g["brk_i"] >= 0]
        for r in b.sample(min(20, len(b)), random_state=int(rng.integers(1e9))).itertuples():
            tr = trade(r.symbol, int(r.brk_i) + 1)
            if tr:
                T["R2"].append(tr)

    def stats(tl, kind=None):
        if not tl:
            return {}
        df = pd.DataFrame(tl)
        r = df["net"].values
        w, l = r[r > 0], r[r <= 0]
        mon = df.groupby(df["entry"].dt.to_period("M"))["net"].agg(["mean", "count"])
        mon_net = mon["mean"] * mon["count"] / 20
        cum = np.cumsum(df.sort_values("exit")["net"].values)
        out = dict(trades=len(r), win_rate=round(float((r > 0).mean()), 3),
                   avg_win=round(float(w.mean()), 4) if len(w) else None, avg_loss=round(float(l.mean()), 4) if len(l) else None,
                   profit_factor=round(float(w.sum() / -l.sum()), 3) if l.sum() < 0 else None,
                   net_per_trade=round(float(r.mean()), 4), spy_same_days=round(float(df["spy"].mean()), 4),
                   months=int(len(mon)), months_positive=round(float((mon_net > 0).mean()), 3),
                   net_per_month=round(float(mon_net.mean()), 4), worst_month=round(float(mon_net.min()), 4),
                   worst_run_trade_units=round(float((cum - np.maximum.accumulate(cum)).min()), 2),
                   avg_days=round(float(df["days"].mean()), 1))
        if kind == "B1":
            out["breakout_came"] = round(float(df["y"].mean()), 3)
        if kind == "B2":
            out["false_breakout"] = round(float(((df["net"] < -0.06) & (df["days"] <= 10)).mean()), 3)
        return out

    for k, tl in T.items():
        full = stats(tl, k)
        test_a = stats([x for x in tl if x["entry"].year <= 2022], k)
        test_b = stats([x for x in tl if x["entry"].year >= 2023], k)
        emit(k, dict(all_2019_2026=full, y2019_2022=test_a, y2023_2026=test_b))
    # where it is right: buckets on 2019-2022, the fixed rule, then 2023-2026
    B = pd.DataFrame(T["B1"])
    early = B[B["entry"].dt.year <= 2022].copy()
    late = B[B["entry"].dt.year >= 2023].copy()
    cuts = {"squeeze": early["squeeze"].quantile([1 / 3, 2 / 3]).values, "ldv": early["ldv"].quantile([1 / 3, 2 / 3]).values,
            "spyvol": early["spyvol"].quantile([0.5]).values}

    def tag(df):
        df = df.copy()
        df["b_squeeze"] = np.digitize(df["squeeze"], cuts["squeeze"])
        df["b_size"] = np.digitize(df["ldv"], cuts["ldv"])
        df["b_spyvol"] = np.digitize(df["spyvol"], cuts["spyvol"])
        df["b_dryup"] = (df["dryup"] < 0.5).astype(int)
        df["b_near_high"] = (df["d_hi60"] >= 0.67).astype(int)
        df["b_spy200"] = df["spy200"].astype(int)
        df["b_quarter"] = df["q"]
        return df

    early, late = tag(early), tag(late)
    base = float(early["net"].mean())
    buckets, keep = {}, []
    for b in ("b_squeeze", "b_size", "b_spyvol", "b_dryup", "b_near_high", "b_spy200", "b_quarter"):
        for v, g in early.groupby(b):
            key = f"{b}={v}"
            buckets[key] = dict(n=int(len(g)), net=round(float(g["net"].mean()), 4), win=round(float((g["net"] > 0).mean()), 3),
                                breakout_came=round(float(g["y"].mean()), 3))
            if len(g) >= 100 and g["net"].mean() >= base + 0.005:
                keep.append((b, v))
    emit("where_right_2019_2022", dict(base_net=round(base, 4), buckets=buckets, kept=[f"{b}={v}" for b, v in keep]))
    if keep:
        mask = np.zeros(len(late), dtype=bool)
        for b, v in keep:
            mask |= (late[b] == v).values
        sel = late[mask]
    else:
        sel = late.iloc[0:0]
    emit("kept_buckets_2023_2026", dict(kept_only=stats(sel.to_dict("records")), all_b1=stats(late.to_dict("records"))))
    print("BRK_DONE")


if __name__ == "__main__":
    main()
