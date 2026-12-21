"""Independent re-run of D's C6 "big flush" (stream A, 21.12.2026, at D's request on #1). Written from scratch: no
code from experiments/daytrade_search.py. Same rule as D's chosen variant, pre-registered by D:
  a 5-minute bar (Binance, UTC) that falls >= 5% open-to-close on >= 10x the coin's median 5-minute volume of the
  previous UTC day; buy at that bar's close; target +5%, stop -4% (stop first when a bar hits both, filled at the
  worse of the stop and the bar's open, less 0.05% slippage); out after 30 minutes or at the end of the UTC day.
  Cost 0.10% per side. Train 2017-2022, hold-out 2023-2026. At most 4 flush signals (<= -2% on >= 5x) per coin-day,
  as in D's run; days with fewer than 280 bars (and coin-days whose previous day had fewer) are skipped.
Differences on purpose: exits walk by TIME (bars within 30 minutes), not by array index, so a missing bar can't
stretch the hold; the random twin is the same coin at the same time of day on a random one of its previous 10
complete days, with its own seed.
Extra checks (all pre-registered here before the run): next-bar-open entry; 0.20% per side; without each coin's last
30 days before it stopped trading (> 40 days before the data end); top 20 coins by dollar volume only; how much of
the profit comes from the best 10 trades, the best 3 coins and the best 5 days.
Codex 21.12: a window whose closing bar is missing (and no stop or target hit) is flagged; the base result is
also reported on full windows only (strategy and twin).
Usage: c6_rerun.py --crypto-run RUN. Writes out/c6_rerun.json, prints C6R lines."""
import json
import os
import subprocess
import sys
import zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)  # runner only

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUN = sys.argv[sys.argv.index("--crypto-run") + 1]
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/c6_rerun.json", "w"), indent=1, default=str)
    print("C6R " + json.dumps({k: v}, default=str), flush=True)


def get_artifact(run_id, name="experiment-output", dest="/tmp/c6"):
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    h = ["-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json"]
    arts = json.loads(subprocess.check_output(["curl", "-sS", *h,
                                               f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = next(a["id"] for a in arts["artifacts"] if a["name"] == name)
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/c6.zip", *h,
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    with zipfile.ZipFile("/tmp/c6.zip") as z:
        z.extract("crypto_5m.parquet", dest)
    return os.path.join(dest, "crypto_5m.parquet")


def load():
    df = pd.read_parquet(get_artifact(RUN), columns=["t", "symbol", "open", "high", "low", "close", "volume"])
    df["t"] = pd.to_datetime(df["t"], utc=True)
    df = df.drop_duplicates(["symbol", "t"]).sort_values(["symbol", "t"]).reset_index(drop=True)
    df["day"] = df["t"].dt.floor("D")
    return df


def signals(df):
    g = df.groupby(["symbol", "day"])
    cnt = g["close"].transform("size")
    med = g["volume"].transform("median")
    first_min = g["t"].transform("min")
    # previous UTC day's median volume and bar count, only when it is the calendar day before
    per = g.agg(n=("close", "size"), mv=("volume", "median")).reset_index()
    per["next_day"] = per["day"] + pd.Timedelta(days=1)
    prev = per.rename(columns={"day": "pday", "next_day": "day", "n": "pn", "mv": "pmv"})
    df = df.merge(prev[["symbol", "day", "pn", "pmv"]], on=["symbol", "day"], how="left")
    df["n"] = cnt.values
    df["ok"] = (df["n"] >= 280) & (first_min.values == df["day"].values) & (df["pn"] >= 280) & (df["pmv"] > 0)
    r = df["close"] / df["open"] - 1
    weak = (r <= -0.02) & (df["volume"] >= 5 * df["pmv"]) & df["ok"]
    df["ord"] = weak.astype(int).groupby([df["symbol"], df["day"]]).cumsum()
    sig = weak & (df["ord"] <= 4) & (r <= -0.05) & (df["volume"] >= 10 * df["pmv"])
    return df, np.flatnonzero(sig.values)


def walk(t, o, h, l, c, i, e, cost, stop=0.04, tp=0.05, slip=0.0005, mins=30):
    """Long from price e after bar i closes; bars strictly after t[i]'s bar, within `mins` minutes and the UTC day."""
    t0 = t[i]
    end_t = min(t0 + np.timedelta64(mins, "m"), t0.astype("datetime64[D]") + np.timedelta64(1, "D") - np.timedelta64(5, "m"))
    j1 = np.searchsorted(t, end_t, side="right")
    if j1 <= i + 1:
        return None
    sp, tq = e * (1 - stop), e * (1 + tp)
    for j in range(i + 1, j1):
        if l[j] <= sp:
            return min(sp, o[j]) * (1 - slip) / e - 1 - 2 * cost, _gapless(t, i, j)
        if h[j] >= tq:
            return tq / e - 1 - 2 * cost, _gapless(t, i, j)
    return c[j1 - 1] / e - 1 - 2 * cost, bool(t[j1 - 1] == end_t) and _gapless(t, i, j1 - 1)
    # Codex 21.12: a missing bar anywhere from the entry to the exit (the end bar, or one inside that a stop may
    # have hit) flags the window instead of being passed over quietly


FIVE = np.timedelta64(5, "m")


def _gapless(t, i, j):
    """True when bars i..j are consecutive 5-minute bars (no bar missing between the entry and the exit)."""
    return bool(j > i and (np.diff(t[i:j + 1]) == FIVE).all())


def run_variant(df, idx, cost=0.001, next_open=False, rng_seed=11):
    rng = np.random.default_rng(rng_seed)
    t = df["t"].values.astype("datetime64[ns]")
    o, h, l, c = (df[x].values.astype(float) for x in ("open", "high", "low", "close"))
    sym = df["symbol"].values
    ok = df["ok"].values
    days = df["day"].values.astype("datetime64[D]")
    # index of each symbol's block for twin lookups
    names, first = np.unique(sym, return_index=True)
    order = np.argsort(first)
    names, first = names[order], first[order]
    starts = {s: (a, b) for s, a, b in zip(names, first, np.r_[first[1:], len(sym)])}
    rows = []
    for i in idx:
        if next_open:
            if i + 1 >= len(t) or sym[i + 1] != sym[i] or t[i + 1] - t[i] != np.timedelta64(5, "m"):
                continue
            e, ii = o[i + 1], i + 1
            # entering at the next open: the next bar itself can stop or hit the target
            t0 = t[i]
            end_t = min(t0 + np.timedelta64(30, "m"), t0.astype("datetime64[D]") + np.timedelta64(1, "D") - np.timedelta64(5, "m"))
            a, b = starts[sym[i]]
            j1 = a + np.searchsorted(t[a:b], end_t, side="right")      # search only this coin's (sorted) times
            sp, tq = e * 0.96, e * 1.05
            net, full = None, True
            for j in range(ii, j1):
                if l[j] <= sp:
                    net = min(sp, o[j]) * 0.9995 / e - 1 - 2 * cost
                    break
                if h[j] >= tq:
                    net = tq / e - 1 - 2 * cost
                    break
            else:
                if j1 > ii:
                    net, full = c[j1 - 1] / e - 1 - 2 * cost, bool(t[j1 - 1] == end_t) and _gapless(t, i, j1 - 1)
            if net is not None and j < j1 and full:
                full = _gapless(t, i, j)
        else:
            a, b = starts[sym[i]]
            w = walk(t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], i - a, c[i], cost)
            net, full = w if w else (None, True)
        if net is None:
            continue
        # twin: same coin, same time of day, one of its previous 10 complete days
        a, b = starts[sym[i]]
        tod = t[i] - days[i].astype("datetime64[ns]")
        cands = []
        for back in range(1, 11):
            tt = t[i] - np.timedelta64(back, "D")
            j = a + np.searchsorted(t[a:b], tt)
            if j < b and t[j] == tt and ok[j]:
                cands.append(j)
        if not cands:
            continue
        j = cands[rng.integers(len(cands))]
        w = walk(t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], j - a, c[j], cost)
        if w is None:
            continue
        tw, tw_full = w
        rows.append((pd.Timestamp(t[i]), sym[i], net, tw, full, tw_full))
    return pd.DataFrame(rows, columns=["t", "sym", "net", "tw", "full", "tw_full"])


def boot_p(x, days, n=2000, seed=5):
    """p of mean <= 0, resampling whole days."""
    if len(x) < 20:
        return None
    d = pd.Series(x).groupby(np.asarray(days)).sum()
    cnt = pd.Series(np.ones(len(x))).groupby(np.asarray(days)).sum()
    rng = np.random.default_rng(seed)
    k = len(d)
    s = rng.integers(0, k, size=(n, k))
    means = d.values[s].sum(1) / cnt.values[s].sum(1)
    return float((means <= 0).mean())


def summary(r, total_days):
    out = {}
    for name, part in (("train", r[r["t"].dt.year <= 2022]), ("hold", r[r["t"].dt.year >= 2023])):
        if part.empty:
            out[name] = dict(n=0)
            continue
        net, dif = part["net"], part["net"] - part["tw"]
        best = net.sort_values(ascending=False)
        coin = part.groupby("sym")["net"].sum().sort_values(ascending=False)
        day = part.groupby(part["t"].dt.floor("D"))["net"].sum().sort_values(ascending=False)
        tot = net.sum()
        out[name] = dict(
            n=int(len(part)), net=round(float(net.mean()) * 100, 3), median=round(float(net.median()) * 100, 3),
            win=round(float((net > 0).mean()) * 100, 1), vs_twin=round(float(dif.mean()) * 100, 3),
            p_net=boot_p(net.values, part["t"].dt.floor("D").values),
            p_twin=boot_p(dif.values, part["t"].dt.floor("D").values),
            net_wo_best10=round(float(best.iloc[10:].mean()) * 100, 3) if len(best) > 20 else None,
            share_best3_coins=round(float(coin.iloc[:3].sum() / tot), 2) if tot > 0 else None,
            best3_coins=list(coin.index[:3]), share_best5_days=round(float(day.iloc[:5].sum() / tot), 2) if tot > 0 else None,
            by_year={int(y): [int(len(g)), round(float(g["net"].mean()) * 100, 3)] for y, g in part.groupby(part["t"].dt.year)})
    return out


def main():
    df = load()
    emit("data", dict(rows=int(len(df)), coins=int(df["symbol"].nunique()), first=str(df["t"].min()), last=str(df["t"].max())))
    df, idx = signals(df)
    emit("signals", int(len(idx)))
    data_end = df["t"].max()
    last = df.groupby("symbol")["t"].max()
    dead = last[last < data_end - pd.Timedelta(days=40)].dt.tz_localize(None)   # trade times are naive UTC
    dv = (df["close"] * df["volume"]).groupby(df["symbol"]).sum().sort_values(ascending=False)
    top20 = set(dv.index[:20])
    base = run_variant(df, idx)
    emit("base", summary(base, None))
    yr = base["t"].dt.year
    emit("missing_window_end_by_year", {int(y): dict(trades=int(len(g)), strategy_missing=int((~g["full"]).sum()),
                                                     twin_missing=int((~g["tw_full"]).sum()))
                                        for y, g in base.groupby(yr)})
    emit("base_full_windows_only", summary(base[base["full"] & base["tw_full"]], None))
    near_dead = base.apply(lambda r: r["sym"] in dead.index and r["t"] >= dead[r["sym"]] - pd.Timedelta(days=30), axis=1)
    emit("without_last_30_days_of_dead_coins", summary(base[~near_dead], None))
    emit("top20_coins", summary(base[base["sym"].isin(top20)], None))
    emit("cost_0.20_per_side", summary(run_variant(df, idx, cost=0.002), None))
    emit("next_bar_open_entry", summary(run_variant(df, idx, next_open=True), None))
    emit("dead_coins", sorted(dead.index.tolist()))


if __name__ == "__main__":
    main()
