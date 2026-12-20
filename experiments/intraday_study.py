"""Can the big daily moves be used the same day? (owner 20.12: "מה עם העליות שקורות כל יום במניות, אי אפשר לנצל אותם?")

PRE-REGISTERED 2026-12-20 ~00:50 UTC, before any real intraday result was seen.
Data (free Alpaca SIP, see intraday_fetch.py): daily OHLC for the survivorship-free universe, 5-minute regular-session
bars for each day's up to 60 biggest gap-ups >= 4% (group "gap") and 20 random liquid names with a gap under 4%
(group "random"). Liquid = price >= $5 at the prior close and 20-day median dollar volume >= $20M up to the prior day.
A pair is used only if its first 5-minute open is within 3% of the daily open (ticker reuse / bad prints out).
All trades are long, one per symbol per strategy per day, exit at the last close of the day (15:55 bar) or at the stop.
Cost 0.10% per side; a stop fills at the stop minus 0.10% more, or at the bar's open if the bar opens below the stop.
Entry on a break fills at max(level, that bar's open). "Normal 5-minute volume" = 20-day average daily volume / 78.
  S1 gap-and-go 5   (gap): first bar volume >= 3x normal; buy the break of the first 5-minute high from 9:35 to
                    11:00; stop = first-bar low.
  S2 gap-and-go 15  (gap): first 15 minutes volume >= 3x normal x 3; break of the 15-minute high 9:45-11:00; stop
                    = 15-minute low.
  S3 opening range 30 (gap): break of the first 30-minute high 10:00-11:30; stop = its low.
  S4 VWAP reclaim   (gap): after 10:00 a 5-minute close under VWAP, then the first close back over VWAP before
                    14:00; buy that close; stop = lowest low of the day so far.
  S5 opening range 30 (random): as S3 on the random liquid names (is it about the gap at all?).
  S6 10:00 leaders  (gap + random): at the 10:00 close, the 5 names with the biggest move from the prior close
                    among those whose first 30 minutes traded >= 3x normal volume x 6; buy at that close, hold to
                    the close, no stop.
Random baseline for S1-S5: for every trade, a random other name of the same group on the same day, bought at the
close of the same 5-minute bar, stop at the same percentage distance, same exit and costs. For S6: 5 random names of
the day's picks bought at the same 10:00 close.
Test: weekly mean (strategy - random), 3-week block bootstrap, Bonferroni x6, per period 2016-2018 (information),
2019-2022 and 2023-2026. A strategy PASSES only if p_bonf < 0.05, the difference is positive and its own net per
trade is positive in BOTH 2019-2022 and 2023-2026.
Also reported (descriptive, no test): of each day's 20 biggest gainers (close vs prior close) in the liquid universe,
the share that opened with a gap >= 4%; and the share of S6's 10:00 picks that finished among the day's top 20.
Writes out/intraday_study.json; prints ID_JSON lines.
Usage: intraday_study.py --daily-run RUN --min5-runs RUN1,RUN2
"""
import json
import os
import subprocess
import sys
import zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COST, SLIP, BOOT = 0.001, 0.001, 3000
OUT = {}
ARGS = sys.argv[1:]


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/intraday_study.json", "w"), indent=1)
    print("ID_JSON " + json.dumps({k: v}), flush=True)


def fetch(run_id, dest):
    if os.environ.get("LOCAL_DIR"):
        return os.environ["LOCAL_DIR"]
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == "data-sources-output"][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", f"/tmp/{run_id}.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(f"/tmp/{run_id}.zip") as z:
        z.extractall(dest)
    return dest


def boot(x, seed=7):
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return None, None
    rng = np.random.default_rng(seed)
    n, means = len(x), np.empty(BOOT)
    starts = np.arange(n - 2)
    for b in range(BOOT):
        s = rng.choice(starts, size=n // 3 + 1)
        idx = (s[:, None] + np.arange(3)).ravel()[:n]
        means[b] = x[idx].mean()
    means.sort()
    return [round(float(means[int(.05 * BOOT)]), 5), round(float(means[int(.95 * BOOT)]), 5)], float((means <= 0).mean())


def walk(entry, stop, lows, opens, closes, k0):
    """From bar k0 (the bar after entry) to the end: return net % with the stop rule, or close exit."""
    for k in range(k0, len(closes)):
        if stop is not None and lows[k] <= stop:
            fill = min(stop, opens[k]) * (1 - SLIP)
            return fill / entry - 1 - 2 * COST
    return closes[-1] / entry - 1 - 2 * COST


def main():
    dd = fetch(arg("--daily-run"), "/tmp/dly")
    daily = pd.read_parquet(os.path.join(dd, "daily_ohlc.parquet"))
    daily = daily.sort_values(["symbol", "date"])
    daily["prev_close"] = daily.groupby("symbol")["close"].shift(1)
    daily["avgvol"] = daily.groupby("symbol")["volume"].transform(lambda v: v.rolling(20, min_periods=15).mean().shift(1))
    daily["dv"] = daily.groupby("symbol", group_keys=False).apply(
        lambda g: (g["close"] * g["volume"]).rolling(20, min_periods=15).median().shift(1))
    daily["ret"] = daily["close"] / daily["prev_close"] - 1
    daily["gap"] = daily["open"] / daily["prev_close"] - 1
    liq = daily[(daily["prev_close"] >= 5) & (daily["dv"] >= 20e6) & daily["ret"].between(-0.9, 3.0)]
    # descriptive: where do the day's biggest gainers come from?
    top = liq.sort_values(["date", "ret"], ascending=[True, False]).groupby("date").head(20)
    emit("top20_gainers", dict(days=int(top["date"].nunique()), avg_gain=round(float(top["ret"].mean()), 4),
                               share_gap_4pct=round(float((top["gap"] >= 0.04).mean()), 3),
                               share_gap_2pct=round(float((top["gap"] >= 0.02).mean()), 3),
                               gain_after_open=round(float((top["close"] / top["open"] - 1).mean()), 4)))
    top_set = set(zip(top["date"], top["symbol"]))
    info = daily.set_index(["date", "symbol"])[["open", "prev_close", "avgvol"]]
    del daily, liq, top

    frames, picks = [], []
    for r in arg("--min5-runs").split(","):
        d = fetch(r, f"/tmp/m{r}")
        for f in os.listdir(d):
            if f.startswith("min5_pick_"):
                picks.append(pd.read_parquet(os.path.join(d, f)))
            elif f.startswith("min5_") and f.endswith(".parquet"):
                frames.append(pd.read_parquet(os.path.join(d, f)))
    m5 = pd.concat(frames, ignore_index=True)
    pk = pd.concat(picks, ignore_index=True)
    m5 = m5.merge(pk[["date", "symbol", "group"]], on=["date", "symbol"]).sort_values(["date", "symbol", "m"])
    emit("data", dict(pairs=int(m5.groupby(["date", "symbol"]).ngroups), days=int(m5["date"].nunique()),
                      first=str(m5["date"].min().date()), last=str(m5["date"].max().date())))

    trades = {k: [] for k in ("S1", "S2", "S3", "S4", "S5")}
    rand = {k: [] for k in trades}
    s6, s6r, kept, dropped = [], [], 0, 0
    rng = np.random.default_rng(42)
    for t, day in m5.groupby("date", sort=True):
        pairs = {}
        for sym, g in day.groupby("symbol", sort=False):
            key = (t, sym)
            if key not in info.index or g["m"].iloc[0] != 0 or len(g) < 60:
                dropped += 1
                continue
            o_d, pc, av = info.loc[key]
            if not (pc > 0) or abs(g["open"].iloc[0] / o_d - 1) > 0.03 or not (av > 0):
                dropped += 1
                continue
            kept += 1
            pairs[sym] = dict(grp=g["group"].iloc[0], m=g["m"].values, o=g["open"].values.astype(float),
                              h=g["high"].values.astype(float), l=g["low"].values.astype(float),
                              c=g["close"].values.astype(float), v=g["volume"].values.astype(float), pc=float(pc),
                              nv=float(av) / 78.0)
        if not pairs:
            continue
        wk = t.to_period("W")

        def rnd_trade(name, grp, sym, k_entry, stop_pct):
            others = [s for s, p in pairs.items() if p["grp"] == grp and s != sym]
            if not others:
                return
            p = pairs[others[rng.integers(len(others))]]
            k = np.searchsorted(p["m"], pairs[sym]["m"][k_entry])
            if k >= len(p["m"]) - 1 or p["m"][k] != pairs[sym]["m"][k_entry]:
                return
            e = p["c"][k]
            st = e * (1 - stop_pct) if stop_pct is not None else None
            rand[name].append((t, wk, walk(e, st, p["l"], p["o"], p["c"], k + 1)))

        def brk(name, sym, p, nbars, last_m, vol_mult):
            m = p["m"]
            first = m < nbars * 5
            if first.sum() < nbars or p["v"][first].sum() < vol_mult * nbars * p["nv"]:
                return
            lvl, stp = p["h"][first].max(), p["l"][first].min()
            for k in np.where((m >= nbars * 5) & (m <= last_m))[0]:
                if p["h"][k] > lvl:
                    e = max(lvl, p["o"][k])
                    if p["l"][k] <= stp:                     # same bar takes out the stop: count it as a stop
                        r = min(stp, p["o"][k]) * (1 - SLIP) / e - 1 - 2 * COST
                    else:
                        r = walk(e, stp, p["l"], p["o"], p["c"], k + 1) if k + 1 < len(m) else p["c"][-1] / e - 1 - 2 * COST
                    trades[name].append((t, wk, r, (e - stp) / e))
                    rnd_trade(name, p["grp"], sym, k, (e - stp) / e)
                    return

        for sym, p in pairs.items():
            if p["grp"] == "gap":
                brk("S1", sym, p, 1, 90, 3)
                brk("S2", sym, p, 3, 90, 3)
                brk("S3", sym, p, 6, 120, 0)
                m = p["m"]
                tp = (p["h"] + p["l"] + p["c"]) / 3
                vw = np.cumsum(tp * p["v"]) / np.maximum(np.cumsum(p["v"]), 1)
                below = False
                for k in range(len(m) - 1):
                    if m[k] < 30:
                        continue
                    if m[k] > 270:
                        break
                    if p["c"][k] < vw[k]:
                        below = True
                    elif below and p["c"][k] > vw[k]:
                        e, stp = p["c"][k], p["l"][:k + 1].min()
                        trades["S4"].append((t, wk, walk(e, stp, p["l"], p["o"], p["c"], k + 1), (e - stp) / e))
                        rnd_trade("S4", "gap", sym, k, (e - stp) / e)
                        break
            else:
                brk("S5", sym, p, 6, 120, 0)
        # S6: 10:00 leaders
        cand = []
        for sym, p in pairs.items():
            k = np.searchsorted(p["m"], 25)
            if k < len(p["m"]) and p["m"][k] == 25 and p["v"][:k + 1].sum() >= 3 * 6 * p["nv"]:
                cand.append((p["c"][k] / p["pc"] - 1, sym, k))
        cand.sort(reverse=True)
        for mv, sym, k in cand[:5]:
            p = pairs[sym]
            s6.append((t, wk, p["c"][-1] / p["c"][k] - 1 - 2 * COST, (t, sym) in top_set))
        allk = [(s, np.searchsorted(p["m"], 25)) for s, p in pairs.items()]
        allk = [(s, k) for s, k in allk if k < len(pairs[s]["m"]) and pairs[s]["m"][k] == 25]
        for j in rng.permutation(len(allk))[:5]:
            s, k = allk[j]
            p = pairs[s]
            s6r.append((t, wk, p["c"][-1] / p["c"][k] - 1 - 2 * COST, (t, s) in top_set))
    emit("pairs_used", dict(kept=kept, dropped=dropped))

    def summarize(name, a, b):
        A = pd.DataFrame(a, columns=["t", "wk", "net", "top" if name == "S6" else "risk"])
        B = pd.DataFrame(b, columns=["t", "wk", "net"] + (["top"] if name == "S6" else []))
        A["t"], B["t"] = pd.to_datetime(A["t"]), pd.to_datetime(B["t"])
        res = {}
        for pn, lo, hi in (("2016_2018", 2016, 2018), ("2019_2022", 2019, 2022), ("2023_2026", 2023, 2026)):
            x = A[(A["t"].dt.year >= lo) & (A["t"].dt.year <= hi)]
            y = B[(B["t"].dt.year >= lo) & (B["t"].dt.year <= hi)]
            if not len(x):
                res[pn] = {}
                continue
            diff = (x.groupby("wk")["net"].mean() - y.groupby("wk")["net"].mean()).dropna()
            ci, p = boot(diff.values)
            r = x["net"].values
            res[pn] = dict(trades=int(len(r)), per_day=round(len(r) / max(1, x["t"].nunique()), 2),
                           win_rate=round(float((r > 0).mean()), 3), avg_win=round(float(r[r > 0].mean()), 4) if (r > 0).any() else None,
                           avg_loss=round(float(r[r <= 0].mean()), 4) if (r <= 0).any() else None,
                           net_per_trade=round(float(r.mean()), 5), random_same_time=round(float(y["net"].mean()), 5) if len(y) else None,
                           weekly_diff=round(float(diff.mean()), 5) if len(diff) else None, ci90=ci, p=p,
                           p_bonf=min(1.0, p * 6) if p is not None else None,
                           big_winners_10pct=round(float((r >= 0.10).mean()), 3))
            if name == "S6":
                res[pn]["hit_top20"] = round(float(x["top"].mean()), 3)
                res[pn]["random_hit_top20"] = round(float(y["top"].mean()), 3) if len(y) else None
        res["passes"] = all(res.get(pp) and res[pp]["p_bonf"] is not None and res[pp]["p_bonf"] < 0.05
                            and res[pp]["weekly_diff"] > 0 and res[pp]["net_per_trade"] > 0 for pp in ("2019_2022", "2023_2026"))
        emit(name, res)

    for k in trades:
        summarize(k, trades[k], rand[k])
    summarize("S6", s6, s6r)
    print("ID_DONE")


if __name__ == "__main__":
    main()
