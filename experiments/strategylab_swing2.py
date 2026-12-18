"""Multi-day swings aiming at 5-10% per trade (owner 14.12.2026: "סווינגים של כמה ימים להשגת תשואה של 5-10 אחוז כל
פעם ואפילו יותר אם מתאפשר"). Daily bars built from the Hugging Face minute data (regular session, split back-adjusted),
2016-01..2026-10, ~2,400 current US index members (survivorship bias: flattering for longs).

HOW THIS DIFFERS from strategylab_swing.py (which failed): that test used R-based exits (3R, 2R+breakeven, ATR stops
on any liquid stock). Here the exits are fixed PERCENT targets (the owner's 5/7.5/10%), the universe is restricted to
stocks that move enough to reach them in days (ATR14 2-10% of price), the stop is wide and volatility-based so costs
are small against the move, and every result is compared with a RANDOM-ENTRY baseline on the same universe and exits,
so a result that is only the market's drift (beta) is not mistaken for an edge.

PRE-REGISTERED (14.12.2026 ~21:55 UTC, before any result is read; no parameter is tuned):
Universe per day d: close >= $5, 20-day average dollar volume >= $20M, ATR14/close between 2% and 10%.
Entries (signal at the close of day d with data up to d; fill at day d+1's OPEN + 0.05% slippage):
  pullback   uptrend pullback: close > SMA200, SMA50 > SMA200, RSI2 < 10, close above the 20-day low
  base_bo    breakout from a base: close > highest high of the previous 40 days, that 40-day range <= 25%,
             volume >= 1.5x the 50-day average, close > SMA50
  event      post-event drift (earnings-like event proxy; the SEC 8-K timing test is a later step): gap >= 5%,
             volume >= 3x the 50-day average, close in the top half of the day's range, close > open
  oversold   oversold bounce: 5-day return <= -15%, RSI2 < 5 (no trend filter)
  random     baseline: 2% of universe stock-days chosen by a fixed hash (no information)
Exits (stop first when a day touches both; a gap through the stop or target fills at the open; no re-entry while in
a trade in the same stock):
  t5 / t75 / t10  target +5% / +7.5% / +10% from the fill, stop = fill - 2 x ATR14 (clamped to 4%..12% of the fill),
                  time stop after 10 / 15 / 15 trading days at the close
  trail           same initial stop; after +5% the stop moves to the fill; then 3 x ATR14 under the highest close;
                  no target; time stop 30 days
Costs: 0.25% round trip main (0.05% slippage per side included in fills + 0.15% fees), grid 0.10% / 0.50%.
Periods: DEV 2016-01..2023-12, TEST 2024-01..2026-10 (TEST read once). Week-block 95% CI on mean net return per trade,
one-sided p vs 0 and vs the random baseline with the same exit, Holm over all entry x exit configurations.
'Pass' = TEST mean net return > 0 AND > random baseline (both Holm p < 0.05) at 0.25%, >= 20 weeks with trades.
Data cleaning added 15.12.2026 03:15 UTC (item 31, after the split check, before this rerun is read): split
adjustment needs raw volume to confirm; trades whose window (60 days before the signal through the exit) contains a
split-shaped price jump that volume did NOT confirm (likely a data error) are dropped.
Account: 20,000, Trading-Lab caps (0.5% risk to the stop, max 3 open, max 50% per position), and for comparison
an equal-weight account (1/3 of equity per position, max 3 open, no leverage); fills taken in signal order,
ties by the stock's 20-day dollar volume. Prints 'SW2 {json}'."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor

for _a in sys.argv[1:]:
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("SW2_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import regime  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2015-01-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
DEV_FROM, TEST_FROM = np.datetime64("2016-01-01"), np.datetime64("2024-01-01")
SLIP, FEE = 0.0005, 0.0015
COSTS = (0.0010, 0.0025, 0.0050)          # total round trip; returns below are stored gross (no slippage, no fee)
MAIN = 0.0025
ENTRIES = ("pullback", "base_bo", "event", "oversold", "random")
EXITS = dict(t5=(0.05, 10), t75=(0.075, 15), t10=(0.10, 15), trail=(None, 30))
MAX_SYMS = int(os.environ.get("SW2_MAX_SYMS", "0") or 0)
BUDGET_MIN = float(os.environ.get("SW2_BUDGET_MIN", "110"))
T0 = time.time()


def out(tag, obj):
    print("SW2 " + json.dumps({"tag": tag, "data": obj},
                              default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def daily(sym):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = sdata.research_timestamps(df["ts"])
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 20000:
        return None
    sd = sdata.from_dataframe(sym, df)
    if sd is None:
        return None
    ok = sd.quality >= 0.5
    bad = np.array([np.datetime64(x[0]) for x in getattr(sd, "split_rejected", [])], dtype="datetime64[D]")
    O = sd.O[ok]
    o = np.where(np.isfinite(O[:, 0]), O[:, 0], np.nan)
    return dict(d=sd.dates[ok], o=o, h=np.nanmax(sd.H[ok], 1), l=np.nanmin(sd.L[ok], 1), c=sd.C[ok, -1],
                v=np.nansum(sd.V[ok], 1), bad=bad)


def prev(x, n=1):
    return np.concatenate([np.full(n, np.nan), x[:-n]])


def sma(x, n):
    s = pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()
    return s


def rsi(c, n):
    d = np.diff(c, prepend=np.nan)
    up = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    dn = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + up / dn)


def signals(b, sym):
    o, h, l, c, v = b["o"], b["h"], b["l"], b["c"], b["v"]
    pc = prev(c)
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr = sma(tr, 14)
    dv20 = sma(c * v, 20)
    v50p = prev(sma(v, 50))
    s20, s50, s200 = sma(c, 20), sma(c, 50), sma(c, 200)
    r2 = rsi(c, 2)
    hh40 = prev(pd.Series(h).rolling(40, min_periods=40).max().to_numpy())
    ll40 = prev(pd.Series(l).rolling(40, min_periods=40).min().to_numpy())
    ll20 = prev(pd.Series(l).rolling(20, min_periods=20).min().to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        atrp = atr / c
        uni = (c >= 5) & (dv20 >= 20e6) & (atrp >= 0.02) & (atrp <= 0.10) & np.isfinite(atr)
        sig = dict(
            pullback=uni & (c > s200) & (s50 > s200) & (r2 < 10) & (c > ll20),
            base_bo=uni & (c > hh40) & (hh40 / ll40 - 1 <= 0.25) & (v >= 1.5 * v50p) & (c > s50),
            event=uni & (o / pc - 1 >= 0.05) & (v >= 3 * v50p) & (c >= (h + l) / 2) & (c > o),
            oversold=uni & (c / prev(c, 5) - 1 <= -0.15) & (r2 < 5),
        )
    n = len(c)
    hsh = np.array([zlib.crc32(f"{sym}{i}".encode()) % 1000 for i in range(n)])
    sig["random"] = uni & (hsh < 20)
    return sig, atr, dv20


def trade(b, i, atr_i, exit_name):
    """Signal at the close of day i; fill at day i+1's open. Returns gross return (no slippage, no fee), exit day,
    hit-target flag and the stop distance as a share of the fill."""
    o, h, l, c = b["o"], b["h"], b["l"], b["c"]
    n = len(c)
    f = i + 1
    if f >= n or not np.isfinite(o[f]):
        return None
    e = o[f]
    dist = min(max(2 * atr_i / e, 0.04), 0.12)
    stop = e * (1 - dist)
    tgt_p, maxd = EXITS[exit_name]
    tgt = e * (1 + tgt_p) if tgt_p else np.inf
    hi_c = e
    for j in range(f, min(n, f + maxd)):
        if j > f and o[j] <= stop:
            return o[j] / e - 1, j, 0, dist
        if l[j] <= stop:
            return stop / e - 1, j, 0, dist
        if j > f and o[j] >= tgt:
            return o[j] / e - 1, j, 1, dist
        if h[j] >= tgt:
            return tgt / e - 1, j, 1, dist
        if exit_name == "trail":
            hi_c = max(hi_c, c[j])
            if hi_c >= e * 1.05:
                stop = max(stop, e, hi_c - 3 * atr_i)
    j = min(n, f + maxd) - 1
    return c[j] / e - 1, j, 0, dist


def worker(sym):
    try:
        b = daily(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if b is None or len(b["c"]) < 260:
        return dict(sym=sym, err="no data")
    try:
        return _worker(sym, b)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err="calc: " + str(e)[:80])


def _worker(sym, b):
    sig, atr, dv20 = signals(b, sym)
    rows = []
    for en in ENTRIES:
        idx = np.where(sig[en] & (b["d"] >= DEV_FROM))[0]
        for xn in EXITS:
            busy = -1
            for i in idx:
                if i <= busy:                    # still in a trade from this entry type and exit
                    continue
                r = trade(b, i, atr[i], xn)
                if r is None:
                    continue
                ret, j, hit, dist = r
                busy = j
                bad = b.get("bad")
                if bad is not None and len(bad) and np.any((bad > b["d"][max(i - 60, 0)]) & (bad <= b["d"][j])):
                    continue                     # window (incl. the 60 signal days) crosses a suspected data error
                rows.append((sym, int(b["d"][i + 1].astype("int64")), int(b["d"][j].astype("int64")), en, xn,
                             float(ret), int(hit), float(dist), int(j - i), float(dv20[i])))
    return dict(sym=sym, rows=rows)


def week_boot(x, wk, iters=2000, seed=7):
    u, inv = np.unique(wk, return_inverse=True)
    s, n = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(iters, len(u)))
    return s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)


def tstats(g, cost, base=None):
    net = g["ret"].to_numpy() - cost      # cost = total round trip incl. slippage
    if len(net) < 20:
        return dict(n=int(len(net)))
    wk = g["week"].to_numpy()
    dist = week_boot(net, wk)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    w, ls = net[net > 0], net[net <= 0]
    res = dict(n=int(len(net)), weeks=int(len(np.unique(wk))), avg_net_pct=round(100 * float(net.mean()), 3),
               ci_week_pct=[round(100 * float(lo), 3), round(100 * float(hi), 3)],
               p=float((np.sum(dist <= 0) + 1) / (len(dist) + 1)), win=round(float((net > 0).mean()), 3),
               target_hit=round(float(g["hit"].mean()), 3), avg_win_pct=round(100 * float(w.mean()), 2) if len(w) else None,
               avg_loss_pct=round(100 * float(ls.mean()), 2) if len(ls) else None,
               avg_days=round(float(g["days"].mean()), 1), median_stop_pct=round(100 * float(g["dist"].median()), 2))
    if base is not None and len(base) >= 20:
        bnet = base["ret"].to_numpy() - cost
        bd = week_boot(bnet, base["week"].to_numpy(), seed=11)
        diff = dist - bd
        res["vs_random_pct"] = round(100 * float(net.mean() - bnet.mean()), 3)
        res["p_vs_random"] = float((np.sum(diff <= 0) + 1) / (len(diff) + 1))
    return res


def account(g, cost, mode, start=20000.0):
    """Trades in fill-day order (ties: larger dollar volume first); at most 3 open; equity booked at exit."""
    g = g.sort_values(["fill", "dv20"], ascending=[True, False], kind="stable")
    eq, open_pos, pts, n_tr, skipped = start, [], [], 0, 0
    for fill, ex_, ret, dist in g[["fill", "exit", "ret", "dist"]].itertuples(index=False):
        for p in [p for p in open_pos if p[0] < fill]:
            eq += p[1]
            pts.append((p[0], eq))
            open_pos.remove(p)
        if len(open_pos) >= 3:
            skipped += 1
            continue
        if mode == "caps":
            size = min(0.005 * eq / (dist + cost), 0.5 * eq)
        else:
            size = eq / 3
        open_pos.append((ex_, size * (ret - cost)))
        n_tr += 1
    for p in sorted(open_pos):
        eq += p[1]
        pts.append((p[0], eq))
    if not pts:
        return dict(trades=0)
    c = np.array([start] + [x[1] for x in sorted(pts)])
    dd = float(np.max((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)))
    return dict(trades=n_tr, skipped_cap=skipped, end_ils=round(float(c[-1]), 0), return_pct=round(100 * (c[-1] / start - 1), 1),
                max_dd_pct=round(100 * dd, 1))


def universe():
    import csv
    rows = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    s = sorted(set(rows) - {"SPY", "QQQ"})
    return s[:MAX_SYMS] if MAX_SYMS else s


def main():
    out("preregistered", dict(entries=ENTRIES, exits={k: dict(target=v[0], max_days=v[1]) for k, v in EXITS.items()},
                              costs=COSTS, main_cost=MAIN, dev="2016-01..2023-12", test="2024-01..2026-10",
                              universe="close>=5, $vol20>=20M, ATR14 2-10%",
                              pass_rule="TEST mean net > 0 and > random, Holm p < 0.05 at 0.25%, >= 20 weeks"))
    syms = universe()
    spy = daily("SPY")
    out("start", dict(universe=len(syms)))
    rows, errs, done = [], 0, 0
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(worker, syms, chunksize=4):
            done += 1
            if r.get("err"):
                errs += 1
            rows += r.get("rows", [])
            if done % 200 == 0:
                out("progress", dict(done=done, minutes=round((time.time() - T0) / 60, 1)))
            if (time.time() - T0) / 60 > BUDGET_MIN:
                out("budget", dict(stopped_after=done))
                break
    df = pd.DataFrame(rows, columns=["sym", "fill", "exit", "entry", "xn", "ret", "hit", "dist", "days", "dv20"])
    df["week"] = (df["fill"] + 3) // 7
    fd = df["fill"].to_numpy().astype("datetime64[D]")
    df["period"] = np.where(fd < TEST_FROM, "dev", "test")
    out("data", dict(stocks=done, errors=errs, trades=len(df), by_entry=df[df.xn == "t5"].groupby("entry").size().to_dict(),
                     minutes=round((time.time() - T0) / 60, 1)))
    # market benchmark: SPY buy and hold over each period
    sd, sc = spy["d"], spy["c"]
    bench = {}
    for per, a, z in (("dev", DEV_FROM, TEST_FROM), ("test", TEST_FROM, np.datetime64("2026-10-24"))):
        m = (sd >= a) & (sd < z)
        bench[per] = round(100 * float(sc[m][-1] / sc[m][0] - 1), 1)
    out("spy_buy_and_hold_pct", bench)
    res, keys, pv, pvr = {}, [], [], []
    for en in ENTRIES:
        for xn in EXITS:
            row = {}
            for per in ("dev", "test"):
                g = df[(df.entry == en) & (df.xn == xn) & (df.period == per)]
                base = df[(df.entry == "random") & (df.xn == xn) & (df.period == per)] if en != "random" else None
                row[per] = {f"{100 * c:.2f}%": tstats(g, c, base) for c in COSTS}
            res[(en, xn)] = row
            t = row["test"][f"{100 * MAIN:.2f}%"]
            if en != "random" and t.get("n", 0) >= 20:
                keys.append((en, xn))
                pv.append(t["p"])
                pvr.append(t.get("p_vs_random", 1.0))
    h1, h2 = stats.holm(pv), stats.holm(pvr)
    adj = {k: (a, b) for k, a, b in zip(keys, h1, h2)}
    for (en, xn), row in res.items():
        if (en, xn) in adj:
            row["test_holm_p"], row["test_holm_p_vs_random"] = round(adj[(en, xn)][0], 4), round(adj[(en, xn)][1], 4)
        out("config", dict(entry=en, exit=xn, **row))
    # best exit per entry chosen on DEV (avg net at 0.25%, n >= 300), read on TEST
    for en in ENTRIES:
        cands = [(res[(en, xn)]["dev"][f"{100 * MAIN:.2f}%"].get("avg_net_pct", -99), xn) for xn in EXITS
                 if res[(en, xn)]["dev"][f"{100 * MAIN:.2f}%"].get("n", 0) >= 300]
        if cands:
            xn = max(cands)[1]
            acc = {f"{per}|{mode}": account(df[(df.entry == en) & (df.xn == xn) & (df.period == per)], MAIN, mode)
                   for per in ("dev", "test") for mode in ("caps", "equal")}
            out("chosen_on_dev", dict(entry=en, exit=xn, dev=res[(en, xn)]["dev"][f"{100 * MAIN:.2f}%"],
                                      test=res[(en, xn)]["test"][f"{100 * MAIN:.2f}%"],
                                      test_holm_p=adj.get((en, xn), (None, None))[0],
                                      test_holm_p_vs_random=adj.get((en, xn), (None, None))[1], accounts_20000=acc))
    # by year on TEST and DEV for the chosen configs: is it the market?
    yr = df["fill"].to_numpy().astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    df["year"] = yr
    byy = {}
    for en in ENTRIES:
        g = df[(df.entry == en) & (df.xn == "t75")]
        byy[en] = {int(y): round(100 * float((gg["ret"] - MAIN).mean()), 2) for y, gg in g.groupby("year")}
    out("by_year_t75_avg_net_pct", byy)
    # item 20: results by market regime (SPY trend and volatility, known at the previous close)
    df["regime"] = regime.for_dates(spy["d"], spy["c"], df["fill"].to_numpy().astype("datetime64[D]"))
    df["trend"] = [x.split("_")[0] for x in df["regime"]]
    byr = {}
    for en in ENTRIES:
        for xn in ("t75", "trail"):
            g = df[(df.entry == en) & (df.xn == xn)]
            byr[f"{en}:{xn}"] = {f"{per}|{k}": dict(n=len(gg), avg_net_pct=round(100 * float((gg["ret"] - MAIN).mean()), 3))
                                 for (per, k), gg in g.groupby(["period", "regime"]) if len(gg) >= 30}
            byr[f"{en}:{xn}"].update({f"{per}|trend_{k}": dict(n=len(gg), avg_net_pct=round(100 * float((gg["ret"] - MAIN).mean()), 3))
                                      for (per, k), gg in g.groupby(["period", "trend"]) if len(gg) >= 30})
    out("by_regime", byr)
    passed = [f"{en}:{xn}" for (en, xn) in keys
              if res[(en, xn)]["test"][f"{100 * MAIN:.2f}%"]["avg_net_pct"] > 0 and adj[(en, xn)][0] < 0.05
              and adj[(en, xn)][1] < 0.05 and res[(en, xn)]["test"][f"{100 * MAIN:.2f}%"]["weeks"] >= 20]
    out("verdict", dict(passed=passed, tested=len(keys)))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
