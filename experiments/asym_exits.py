"""Big winners, small losers (owner 20.12: "אני רוצה את העסקאות הגדולות האלה ולהמנע מההפסדים").

PRE-REGISTERED 2026-12-20 00:10 UTC, before any run. New York survivorship-free daily data 2016..2026-11, universe
raw close >= $5 and 20-day median dollar volume >= $20M. Cost 0.10% per side (realistic, see blindspot.py).
Entries (long only, at the close AFTER the signal day, at most 20 new trades a week, the strongest volume first):
  E1 breakout : a close above the highest close of the 60 days before, on >= 1.5x 20-day median volume.
  E2 news day : a close up >= 8% on >= 3x volume.
  E3 losers   : every Friday the 20 worst 5-day returns.
  R0 random   : every Friday 20 random eligible names (seed 0): the same exits on no setup at all, so an exit rule
                is not credited to an entry.
ADDED 2026-12-20 00:15 UTC (owner: "תוסיף את כל מה שציינת"), before any real result was read:
  E4 leader base : 6-month return in the top fifth, within 10% of the 252-day high, a quiet base (20-day range <= half
                   of the 60-day range), then a close above the 20-day high on >= 1.5x volume (Minervini/O'Neil style).
  E5 earnings-like gap (PROXY: no free earnings dates here): a close up >= 5% on >= 4x volume.
  E6 pullback in a leader: 6-month return in the top fifth, above the 200-day average, 5-day return <= -7%.
  Every entry also "_upmkt": only when SPY closed above its 200-day average on the signal day.
  Sector leaders are NOT tested: no free point-in-time sector map in our data (SEC needs a contact header we keep
  for the data workflow only); listed as skipped.
Exits (no fixed target; winners run up to 60 days; decisions on closes only):
  initial stop -3%, -5%, or 2.5 x the stock's 20-day daily volatility;
  trailing stop 10%, 15%, 20% under the highest close, or 3 x the 20-day daily volatility;
  = 12 exit pairs per entry. The pair is CHOSEN on 2016-2020 only (best net per trade) and then reported on 2021-2026,
  which the choice never saw. All 12 are listed too, so nothing is hidden.
Reported per entry and period: trades, win rate, avg win, avg loss, net per trade, net per month (each trade 1/20
of capital), months positive, worst month, worst losing run (trade units), and how many trades reached +5/+10/+20%
at any close while held (MFE) and how many ENDED at +5/+10/+20% or more.
Writes out/asym_exits.json; prints ASYM_JSON lines.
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
STOPS = {"stop3": ("fix", 0.03), "stop5": ("fix", 0.05), "stopVol": ("vol", 2.5)}
TRAILS = {"trail10": ("fix", 0.10), "trail15": ("fix", 0.15), "trail20": ("fix", 0.20), "trailVol": ("vol", 3.0)}
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/asym_exits.json", "w"), indent=1)
    print("ASYM_JSON " + json.dumps({k: v}), flush=True)


def run(px, stop, trail):
    """px: closes from entry on. Returns (gross, days, mfe)."""
    px = px[~np.isnan(px)]
    if len(px) < 2:
        return None
    e = px[0]
    peak = e
    mfe = 0.0
    last = min(len(px) - 1, MAXD)
    for i in range(1, last + 1):
        p = px[i]
        peak = max(peak, p)
        mfe = max(mfe, p / e - 1)
        if p <= e * (1 - stop) or p <= peak * (1 - trail):
            return p / e - 1, i, mfe
    return px[last] / e - 1, last, mfe


def stats(df):
    if not len(df):
        return {}
    r = df["net"].values
    w, l = r[r > 0], r[r <= 0]
    allm = pd.period_range(df["entry"].min(), df["entry"].max(), freq="M")
    mon = df.groupby(df["entry"].dt.to_period("M"))["net"].sum().reindex(allm, fill_value=0.0) / 20
    cum = np.cumsum(df.sort_values("entry")["net"].values)
    g = df["net"] + 2 * COST
    return dict(trades=int(len(r)), win_rate=round(float((r > 0).mean()), 3),
                avg_win=round(float(w.mean()), 4) if len(w) else None, avg_loss=round(float(l.mean()), 4) if len(l) else None,
                net_per_trade=round(float(r.mean()), 4), net_per_month=round(float(mon.mean()), 4),
                months_positive=round(float((mon > 0).mean()), 3), worst_month=round(float(mon.min()), 4),
                worst_run_trade_units=round(float((cum - np.maximum.accumulate(cum)).min()), 2),
                avg_days=round(float(df["days"].mean()), 1),
                reached_5=round(float((df["mfe"] >= 0.05).mean()), 3), reached_10=round(float((df["mfe"] >= 0.10).mean()), 3),
                reached_20=round(float((df["mfe"] >= 0.20).mean()), 3),
                ended_5=round(float((g >= 0.05).mean()), 3), ended_10=round(float((g >= 0.10).mean()), 3),
                ended_20=round(float((g >= 0.20).mean()), 3))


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
    ret = C.pct_change(fill_method=None)
    medv = V.rolling(20, min_periods=15).median()
    U = (R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)
    vol20 = ret.rolling(20, min_periods=15).std()
    vr = V / medv
    dates = C.index
    fri = set(pd.Series(dates, index=dates).groupby([dates.isocalendar().year.values, dates.isocalendar().week.values]).max().values)
    sigs = {
        "E1_breakout": (C > C.rolling(60, min_periods=40).max().shift(1)) & (vr >= 1.5) & U,
        "E2_news_day": (ret >= 0.08) & (vr >= 3) & U,
    }
    r5 = (C / C.shift(5) - 1).where(U)
    rk = r5.rank(axis=1, method="first")
    sigs["E3_losers"] = (rk <= 20) & pd.DataFrame(np.repeat(np.array([t in fri for t in dates])[:, None], C.shape[1], axis=1),
                                                index=dates, columns=C.columns)
    rng = np.random.default_rng(0)
    rnd = np.zeros(C.shape, dtype=bool)
    Uv = U.values
    for k, t in enumerate(dates):
        if t in fri:
            cand = np.where(Uv[k])[0]
            if len(cand):
                rnd[k, rng.choice(cand, min(20, len(cand)), replace=False)] = True
    sigs["R0_random"] = pd.DataFrame(rnd, index=dates, columns=C.columns)
    r126 = (C / C.shift(126) - 1).where(U).rank(axis=1, pct=True)
    hi252 = C.rolling(252, min_periods=120).max()
    rng20 = C.rolling(20).max() - C.rolling(20).min()
    rng60 = C.rolling(60, min_periods=40).max() - C.rolling(60, min_periods=40).min()
    lead = (r126 >= 0.8)
    quiet = (rng20.shift(1) <= 0.5 * rng60.shift(1)) & (C.shift(1) >= 0.9 * hi252.shift(1))
    sigs["E4_leader_base"] = lead & quiet & (C > C.rolling(20).max().shift(1)) & (vr >= 1.5) & U
    sigs["E5_gap_proxy"] = (ret >= 0.05) & (vr >= 4) & U
    sigs["E6_leader_pullback"] = lead & (C > C.rolling(200, min_periods=150).mean()) & (C / C.shift(5) - 1 <= -0.07) & U
    up = (spy > spy.rolling(200, min_periods=150).mean()).values
    for k in list(sigs):
        sigs[k + "_upmkt"] = sigs[k] & up[:, None]
    Cv, VRv, VOLv = C.values, vr.values, vol20.values
    week = pd.Series(dates.to_period("W"), index=dates)
    for ename, sig in sigs.items():
        ii, jj = np.where(sig.values)
        ev = pd.DataFrame({"i": ii, "j": jj, "vr": VRv[ii, jj], "wk": week.values[ii]})
        ev = ev.sort_values(["wk", "vr"], ascending=[True, False]).groupby("wk").head(20)
        ev = ev[ev["i"] + 2 < len(dates)]
        allres = {}
        for sn, (sk, sv) in STOPS.items():
            for tn, (tk, tv) in TRAILS.items():
                rows = []
                for i, j in zip(ev["i"].values, ev["j"].values):
                    i0 = i + 1
                    v = VOLv[i, j] if not np.isnan(VOLv[i, j]) else 0.03
                    stop = sv if sk == "fix" else max(0.02, sv * v)
                    trail = tv if tk == "fix" else max(0.03, tv * v)
                    o = run(Cv[i0:i0 + MAXD + 1, j], stop, trail)
                    if o:
                        rows.append((dates[i0], o[0] - 2 * COST, o[1], o[2]))
                df = pd.DataFrame(rows, columns=["entry", "net", "days", "mfe"])
                df["entry"] = pd.to_datetime(df["entry"])
                allres[f"{sn}+{tn}"] = df
        early = {k: v[v["entry"].dt.year <= 2020]["net"].mean() for k, v in allres.items()}
        best = max(early, key=early.get)
        out = {"chosen_on_2016_2020": best,
               "chosen": {p: stats(allres[best][sel(allres[best], p)]) for p in ("2016_2020", "2021_2026")},
               "all_pairs_net_per_trade": {k: {p: round(float(v[sel(v, p)]["net"].mean()), 4) for p in ("2016_2020", "2021_2026")}
                                           for k, v in allres.items()}}
        emit(ename, out)
    emit("skipped", ["sector leaders: no free point-in-time sector map in this dataset",
                     "real earnings dates: not free here; E5 uses big volume gap days as a proxy"])
    print("ASYM_DONE")


def sel(df, p):
    return (df["entry"].dt.year <= 2020) if p == "2016_2020" else (df["entry"].dt.year >= 2021)


if __name__ == "__main__":
    main()
