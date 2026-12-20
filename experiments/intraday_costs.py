"""Does the opening-breakout edge survive with cheaper execution? (owner 20.12 "תריץ 1 ו-2", item 1: costs)

PRE-REGISTERED 2026-12-20 ~06:45 UTC, before the run. Same data, universe and signals as intraday_study.py (S1 5-min,
S2 15-min, S3 30-min opening-range break on gap-ups >= 4%; S6 the 10:00 leaders). Execution models:
  R0   reference, as before: 0.10% per side, stop fills 0.10% under the stop.
  M1   cheap market orders at a commission-free broker: 0.005% per side regulatory fees; entry pays half a spread of
       0.05% over max(level, bar open); exit at the close in the closing auction 0.02% under the close; a stop fills at
       the stop (or the bar's open if lower) minus 0.10%.
  L1   limit order at the breakout level (S6: at the 10:00 close), placed when the break is seen at the end of that
       5-minute bar, good for the next two bars; it fills at the limit only if a bar trades at least 0.05% under it
       (queue-safe). Not filled -> no trade. Exits and fees as M1. Same-bar stop after the fill counts as a stop.
Random baseline: for every (filled) trade a random other gap-up of the same day bought at the close of the same
5-minute bar with M1 costs, stop at the same percentage distance (none for S6), out at the close.
Test: weekly mean (strategy - random), 3-week block bootstrap, Bonferroni x8 (S1, S2, S3, S6 x M1, L1), periods
2016-2018 (information), 2019-2022, 2023-2026. PASS: p_bonf < 0.05, positive difference and positive own net per trade
in BOTH 2019-2022 and 2023-2026. Reported: fill rate, net per trade, net per signal (missed = 0), trades per day.
Usage: intraday_costs.py --daily-run R --min5-runs R1,R2. Writes out/intraday_costs.json; prints IC_JSON lines.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intraday_study as IS  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = {}
FEE, SPREAD_H, MOC, STOP_SLIP, THRU = 0.00005, 0.0005, 0.0002, 0.001, 0.0005
PERIODS = (("2016_2018", 2016, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026))


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/intraday_costs.json", "w"), indent=1)
    print("IC_JSON " + json.dumps({k: v}), flush=True)


def run_from(e, stop, p, k0, model):
    """Bars from k0 on; entry price e (already filled). Returns net."""
    fee_slip = 2 * 0.001 if model == "R0" else 2 * FEE
    for k in range(k0, len(p["c"])):
        if stop is not None and p["l"][k] <= stop:
            x = min(stop, p["o"][k]) * (1 - STOP_SLIP)
            return x / e - 1 - fee_slip
    x = p["c"][-1] * (1 - (0 if model == "R0" else MOC))
    return x / e - 1 - fee_slip


def main():
    IS.ARGS = sys.argv[1:]
    dd = IS.fetch(IS.arg("--daily-run"), "/tmp/dly")
    daily = pd.read_parquet(os.path.join(dd, "daily_ohlc.parquet")).sort_values(["symbol", "date"])
    daily["prev_close"] = daily.groupby("symbol")["close"].shift(1)
    daily["avgvol"] = daily.groupby("symbol")["volume"].transform(lambda v: v.rolling(20, min_periods=15).mean().shift(1))
    info = daily.set_index(["date", "symbol"])[["open", "prev_close", "avgvol"]]
    del daily
    frames, picks = [], []
    for r in IS.arg("--min5-runs").split(","):
        d = IS.fetch(r, f"/tmp/m{r}")
        for f in os.listdir(d):
            if f.startswith("min5_pick_"):
                picks.append(pd.read_parquet(os.path.join(d, f)))
            elif f.startswith("min5_") and f.endswith(".parquet"):
                frames.append(pd.read_parquet(os.path.join(d, f)))
    m5 = pd.concat(frames, ignore_index=True).merge(pd.concat(picks)[["date", "symbol", "group"]], on=["date", "symbol"])
    m5 = m5[m5["group"] == "gap"].sort_values(["date", "symbol", "m"])
    keys = [(s, mdl) for s in ("S1", "S2", "S3", "S6") for mdl in ("R0", "M1", "L1")]
    res = {k: [] for k in keys}          # (t, wk, net, random_net or nan)
    signals = {k: 0 for k in keys}
    rng = np.random.default_rng(43)
    for t, day in m5.groupby("date", sort=True):
        pairs = {}
        for sym, g in day.groupby("symbol", sort=False):
            key = (t, sym)
            if key not in info.index or g["m"].iloc[0] != 0 or len(g) < 60:
                continue
            o_d, pc, av = info.loc[key]
            if not (pc > 0) or abs(g["open"].iloc[0] / o_d - 1) > 0.03 or not (av > 0):
                continue
            pairs[sym] = dict(m=g["m"].values, o=g["open"].values.astype(float), h=g["high"].values.astype(float),
                              l=g["low"].values.astype(float), c=g["close"].values.astype(float),
                              v=g["volume"].values.astype(float), pc=float(pc), nv=float(av) / 78.0)
        if len(pairs) < 2:
            continue
        wk = t.to_period("W")

        def rnd(sym, mins, stop_pct):
            others = [s for s in pairs if s != sym]
            p = pairs[others[rng.integers(len(others))]]
            k = np.searchsorted(p["m"], mins)
            if k >= len(p["m"]) - 1 or p["m"][k] != mins:
                return np.nan
            e = p["c"][k] * (1 + SPREAD_H)
            return run_from(e, e * (1 - stop_pct) if stop_pct is not None else None, p, k + 1, "M1")

        def brk(name, sym, p, nbars, last_m, vol_mult):
            m = p["m"]
            first = m < nbars * 5
            if first.sum() < nbars or p["v"][first].sum() < vol_mult * nbars * p["nv"]:
                return
            lvl, stp = p["h"][first].max(), p["l"][first].min()
            for k in np.where((m >= nbars * 5) & (m <= last_m))[0]:
                if p["h"][k] <= lvl:
                    continue
                for mdl in ("R0", "M1"):
                    signals[(name, mdl)] += 1
                    e = max(lvl, p["o"][k]) * (1 + (0 if mdl == "R0" else SPREAD_H))
                    if p["l"][k] <= stp:
                        fee = 2 * 0.001 if mdl == "R0" else 2 * FEE
                        r = min(stp, p["o"][k]) * (1 - STOP_SLIP) / e - 1 - fee
                    else:
                        r = run_from(e, stp, p, k + 1, mdl)
                    res[(name, mdl)].append((t, wk, r, rnd(sym, m[k], (e - stp) / e)))
                signals[(name, "L1")] += 1
                for j in range(k + 1, min(k + 3, len(m))):
                    if p["l"][j] < lvl * (1 - THRU):
                        e = lvl
                        if p["l"][j] <= stp:
                            r = min(stp, p["o"][j]) * (1 - STOP_SLIP) / e - 1 - 2 * FEE
                        else:
                            r = run_from(e, stp, p, j + 1, "L1")
                        res[(name, "L1")].append((t, wk, r, rnd(sym, m[j], (e - stp) / e)))
                        break
                return

        for sym, p in pairs.items():
            brk("S1", sym, p, 1, 90, 3)
            brk("S2", sym, p, 3, 90, 3)
            brk("S3", sym, p, 6, 120, 0)
        cand = []
        for sym, p in pairs.items():
            k = np.searchsorted(p["m"], 25)
            if k < len(p["m"]) - 1 and p["m"][k] == 25 and p["v"][:k + 1].sum() >= 18 * p["nv"]:
                cand.append((p["c"][k] / p["pc"] - 1, sym, k))
        cand.sort(reverse=True)
        for mv, sym, k in cand[:5]:
            p = pairs[sym]
            for mdl in ("R0", "M1"):
                signals[("S6", mdl)] += 1
                e = p["c"][k] * (1 + (0 if mdl == "R0" else SPREAD_H))
                res[("S6", mdl)].append((t, wk, run_from(e, None, p, k + 1, mdl), rnd(sym, 25, None)))
            signals[("S6", "L1")] += 1
            lim = p["c"][k]
            for j in range(k + 1, min(k + 3, len(p["m"]))):
                if p["l"][j] < lim * (1 - THRU):
                    res[("S6", "L1")].append((t, wk, run_from(lim, None, p, j + 1, "L1"), rnd(sym, p["m"][j], None)))
                    break
    for (name, mdl), rows in res.items():
        A = pd.DataFrame(rows, columns=["t", "wk", "net", "rnd"])
        A["t"] = pd.to_datetime(A["t"])
        out = {"fill_rate": round(len(A) / max(1, signals[(name, mdl)]), 3)}
        for pn, lo, hi in PERIODS:
            a = A[(A["t"].dt.year >= lo) & (A["t"].dt.year <= hi)]
            if len(a) < 50:
                out[pn] = dict(trades=int(len(a)))
                continue
            dfw = (a["net"] - a["rnd"]).groupby(a["wk"]).mean().dropna().values
            ci, p = IS.boot(dfw)
            sig_n = int(round(len(a) / out["fill_rate"])) if out["fill_rate"] else len(a)
            out[pn] = dict(trades=int(len(a)), per_day=round(len(a) / max(1, a["t"].nunique()), 2),
                           net_per_trade=round(float(a["net"].mean()), 5), net_per_signal=round(float(a["net"].sum() / sig_n), 5),
                           random_cheap=round(float(a["rnd"].mean()), 5), diff=round(float((a["net"] - a["rnd"]).mean()), 5),
                           win_rate=round(float((a["net"] > 0).mean()), 3), ci90=ci, p=p,
                           p_bonf=min(1.0, p * 8) if (p is not None and mdl != "R0") else None)
        out["passes"] = mdl != "R0" and all(out[pp].get("p_bonf") is not None and out[pp]["p_bonf"] < 0.05
                                            and out[pp]["diff"] > 0 and out[pp]["net_per_trade"] > 0
                                            for pp in ("2019_2022", "2023_2026"))
        emit(f"{name}_{mdl}", out)
    print("IC_DONE")


if __name__ == "__main__":
    main()
