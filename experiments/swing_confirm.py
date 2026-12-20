"""Confirm or reject the 3-4 swing methods that looked positive in swing_system2.py (owner 20.12).

PRE-REGISTERED 2026-12-20 00:45 UTC, before any run. Same data, universe, cost 0.10% per side, entries at the next
close, method exits exactly as in swing_system2.py:
  E2 news day (+8% on 3x volume), E5 big up day (+5% on 4x volume), E6 pullback (-7% in 5 days) in a leader above its
  200-day average  -> stop 2.5 x daily volatility, trailing 20%, <= 60 days;
  P1 Tudor Jones   -> stop 1.5 x daily volatility, out under the 200-day average, <= 60 days.
Stronger cleaning: any daily move beyond +75% / -75% is treated as a bad print (that close is set missing) and any
trade still above +300% is dropped and counted (swing_system2.py left an 864% "average win").
1. Significance: per week, mean trade of the method (<= 20 a week, strongest volume first) minus the mean trade of
   20 random candidates that fired ANY method that week (same exit as the method). Block bootstrap (3-week blocks),
   Bonferroni x4, separately for 2019-2022 and 2023-2026 (the same halves as swing_system2; 2016-2018 shown for
   information only). A method passes only with p_bonf < 0.05 and a positive difference in BOTH halves.
2. Real portfolio (what a month really looks like): start 1.0, at most 10 positions, each 10% of equity when it
   opens, signals of a day ranked by volume, skipped when full; daily marking on closes; cost on both sides.
   Reported per method and for all four together: yearly return, total, max drawdown, share of months positive,
   worst month; SPY (price only) on the same dates as a reference line.
   Baseline portfolio: the same random candidates as in 1, with the 20% trailing exit, under the same rules.
Writes out/swing_confirm.json; prints CF_JSON lines.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNIVERSE_TOP", "0")
import ai_daily_edge as E  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from swing_system2 import run_ma, run_trail  # noqa: E402

COST = 0.001
MAXD = 60
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/swing_confirm.json", "w"), indent=1)
    print("CF_JSON " + json.dumps({k: v}), flush=True)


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
    bad = (r0 > 0.75) | (r0 < -0.75)
    C = C.mask(bad)
    emit("cleaning", {"bad_prints_masked": int(bad.values.sum())})
    dates = C.index
    ret = C.pct_change(fill_method=None)
    vr = V / V.rolling(20, min_periods=15).median()
    U = (R >= 5) & ((R * V).rolling(20, min_periods=15).median() >= 20e6)
    vol = ret.rolling(20, min_periods=15).std()
    ma50, ma200 = C.rolling(50, min_periods=35).mean(), C.rolling(200, min_periods=150).mean()
    hi252 = C.rolling(252, min_periods=120).max()
    r5 = C / C.shift(5) - 1
    r126 = (C / C.shift(126) - 1).where(U).rank(axis=1, pct=True)
    stopP = np.maximum(0.02, 1.5 * vol)
    M = {"E2": (ret >= 0.08) & (vr >= 3), "E5": (ret >= 0.05) & (vr >= 4),
         "E6": (r126 >= 0.8) & (C > ma200) & (r5 <= -0.07),
         "P1": (C > ma200) & (ma50 > ma200) & (r5 < 0) & ((hi252 / C - 1) >= 5 * stopP)}
    M = {k: (v & U).fillna(False) for k, v in M.items()}
    anyf = np.zeros(C.shape, dtype=bool)
    for v in M.values():
        anyf |= v.values
    Cv, VRv, VOLv, MA2 = C.values, vr.values, vol.values, ma200.values
    week = dates.to_period("W")
    n = len(dates)

    def trade(meth, i, j):
        i0 = i + 1
        v = VOLv[i, j] if not np.isnan(VOLv[i, j]) else 0.03
        seg = Cv[i0:i0 + MAXD + 1, j]
        if meth == "P1":
            o = run_ma(seg, MA2[i0:i0 + MAXD + 1, j], max(0.02, 1.5 * v))
        else:
            o = run_trail(seg, max(0.02, 2.5 * v), 0.20)
        if not o:
            return None
        return o[0] - 2 * COST, o[1]

    def events(mask):
        ii, jj = np.where(mask)
        ev = pd.DataFrame({"i": ii, "j": jj, "vr": VRv[ii, jj], "wk": week[ii]})
        return ev[ev["i"] + 2 < n].sort_values(["wk", "vr"], ascending=[True, False]).groupby("wk").head(20)

    allc = pd.DataFrame(np.argwhere(anyf), columns=["i", "j"])
    allc = allc[allc["i"] + 2 < n]
    allc["wk"] = week[allc["i"].values]
    rnd = allc.sample(frac=1.0, random_state=0).groupby("wk").head(20)
    dropped = {}
    trades = {}
    for meth, sig in M.items():
        rows = []
        for i, j, wk in events(sig.values)[["i", "j", "wk"]].itertuples(index=False):
            o = trade(meth, i, j)
            if o and o[0] <= 3.0:
                rows.append((dates[i].year, i, j, o[0], o[1], VRv[i, j]))
            elif o:
                dropped[meth] = dropped.get(meth, 0) + 1
        trades[meth] = pd.DataFrame(rows, columns=["yr", "i", "j", "net", "days", "vr"])
        trades[meth]["wk"] = week[trades[meth]["i"].values.astype(int)]
        rr = []
        for i, j, wk in rnd[["i", "j", "wk"]].itertuples(index=False):
            o = trade(meth, i, j)
            if o and o[0] <= 3.0:
                rr.append((dates[i].year, i, o[0]))
        R_ = pd.DataFrame(rr, columns=["yr", "i", "net"])
        R_["wk"] = week[R_["i"].values.astype(int)]
        out = {}
        for pname, lo, hi in (("2016_2018", 2016, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026)):
            a = trades[meth][(trades[meth]["yr"] >= lo) & (trades[meth]["yr"] <= hi)]
            b = R_[(R_["yr"] >= lo) & (R_["yr"] <= hi)]
            diff = (a.groupby("wk")["net"].mean() - b.groupby("wk")["net"].mean()).dropna().values
            ci, p = E.boot(diff, block=3, seed=11)
            out[pname] = dict(trades=int(len(a)), net_per_trade=round(float(a["net"].mean()), 4),
                              random_same_exit=round(float(b["net"].mean()), 4), weekly_diff=round(float(diff.mean()), 4),
                              ci90=ci, p=p, p_bonf=min(1.0, p * 4) if p is not None else None)
        out["passes"] = all(out[pp]["p_bonf"] is not None and out[pp]["p_bonf"] < 0.05 and out[pp]["weekly_diff"] > 0
                            for pp in ("2019_2022", "2023_2026"))
        emit(f"significance_{meth}", out)
    emit("dropped_over_300pct", dropped)
    rows = []
    for i, j in rnd[["i", "j"]].itertuples(index=False):
        o = trade("RND", i, j)
        if o and o[0] <= 3.0:
            rows.append((dates[i].year, i, j, o[0], o[1], VRv[i, j]))
    trades["RND"] = pd.DataFrame(rows, columns=["yr", "i", "j", "net", "days", "vr"])
    # real portfolio
    spyv = spy.values

    def portfolio(sel):
        sig_by_day = {}
        for meth in sel:
            for i, j, v in trades[meth][["i", "j", "vr"]].itertuples(index=False):
                sig_by_day.setdefault(i, []).append((v, j, meth))
        eq, cash = [], 1.0
        pos = []                                            # (j, entry_px, alloc, exit_i, exit_net)
        for i in range(n):
            # exits scheduled today
            keep = []
            for p in pos:
                if p[3] <= i:
                    cash += p[2] * (1 + p[4])
                else:
                    keep.append(p)
            pos = keep
            val = cash + sum(p[2] * (Cv[i, p[0]] / p[1] if not np.isnan(Cv[i, p[0]]) else 1.0) for p in pos)
            eq.append(val)
            for v, j, meth in sorted(sig_by_day.get(i - 1, []), reverse=True):
                if len(pos) >= 10 or any(p[0] == j for p in pos) or np.isnan(Cv[i, j]):
                    continue
                o = trade(meth, i - 1, j)
                if not o or o[0] > 3.0:
                    continue
                alloc = min(cash, 0.10 * val)
                if alloc <= 0:
                    break
                cash -= alloc
                pos.append((j, Cv[i, j], alloc, i + max(o[1], 1), o[0]))
        s = pd.Series(eq, index=dates)
        s = s[s.index >= "2016-03-01"]
        res = {}
        for pname, lo, hi in (("2016_2018", "2016-03-01", "2018-12-31"), ("2019_2022", "2019-01-01", "2022-12-31"), ("2023_2026", "2023-01-01", "2026-12-31")):
            x = s[(s.index >= lo) & (s.index <= hi)]
            sp = spy[(spy.index >= lo) & (spy.index <= hi)]
            yrs = (x.index[-1] - x.index[0]).days / 365.25
            mon = x.groupby(x.index.to_period("M")).last().pct_change().dropna()
            res[pname] = dict(total=round(float(x.iloc[-1] / x.iloc[0] - 1), 4), yearly=round(float((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1), 4),
                              max_drawdown=round(float((x / x.cummax() - 1).min()), 4),
                              months_positive=round(float((mon > 0).mean()), 3), worst_month=round(float(mon.min()), 4),
                              spy_total=round(float(sp.iloc[-1] / sp.iloc[0] - 1), 4),
                              spy_max_drawdown=round(float((sp / sp.cummax() - 1).min()), 4))
        return res

    for name, sel in (("E2", ["E2"]), ("E5", ["E5"]), ("E6", ["E6"]), ("P1", ["P1"]), ("all_four", ["E2", "E5", "E6", "P1"]), ("random_candidates", ["RND"])):
        emit(f"portfolio_{name}", portfolio(sel))
    print("CF_DONE")


if __name__ == "__main__":
    main()
