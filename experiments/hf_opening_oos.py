"""Out-of-sample test of the four opening-momentum setups on the Hugging Face minute data, one job, nothing stored.

Data: syncster-data/historical-market-data (free, no account), read one stock at a time and thrown away.
Universe: the dataset's SP500 + NAS100 + MID_CAP + SMALL_CAP lists as of 10.2026 (~2,400 stocks; delisted stocks
are missing = survivorship bias, which flatters long setups). Test period 2023-01-01 .. 2026-08-31: never used to
build or tune the setups (they were built on Yahoo data 9-12.2026). Same live rules as audit stage 3
(experiments/strategy_audit.py): open $5-100, gap >= 3%, first-candle RVOL >= 2, SPY and QQQ above VWAP and the stock
stronger than QQQ at the signal, signal on a closed candle, fill at the next candle's open + 0.05% slippage, stop
first, out at 15:50, entries until 11:30 ET, 0.5% risk incl. costs, max 3 open, one trade per stock per day.
New with this data: the real pre-market volume (the guide's 200k filter), which Yahoo does not give."""
import csv
import io
import os
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from statistics import mean
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.strategy_audit import B, all_setups, describe, portfolio  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.missed import vwap  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START, END = pd.Timestamp("2022-12-01", tz="UTC"), pd.Timestamp("2026-09-01", tz="UTC")
TEST_FROM = pd.Timestamp("2023-01-01").date()


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def bars5(s):
    df = pd.read_parquet(io.BytesIO(get(f"{BASE}data/stocks/1m/{s[0] if s[0].isalpha() else '0-9'}/{s}.parquet")),
                         columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if df.empty:
        return None
    d = df.set_index(df["ts"].dt.tz_convert("America/New_York"))
    o = d.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    o = o[(o["high"] >= o[["open", "close"]].max(axis=1)) & (o["low"] <= o[["open", "close"]].min(axis=1)) & (o["low"] > 0)]
    m = o.index.hour * 60 + o.index.minute
    o["m"] = m
    o["date"] = o.index.date
    return o[(m >= 240) & (m < 960)]


def to_b(x):
    return [B(t.tz_convert("UTC").to_pydatetime(), r.open, r.high, r.low, r.close, r.volume) for t, r in x.iterrows()]


def collect(s):
    b = bars5(s)
    if b is None or b.empty:
        return s, None
    reg, pre = b[b["m"] >= 570], b[b["m"] < 570]
    g = {d: x for d, x in reg.groupby("date")}
    gp = {d: x for d, x in pre.groupby("date")}
    days = sorted(g)
    if s in ("SPY", "QQQ"):
        return s, {d: to_b(g[d]) for d in days if d >= TEST_FROM}
    first = {d: float(g[d]["volume"].iloc[0]) for d in days}
    out = []
    for n, d in enumerate(days):
        if d < TEST_FROM or n < 6 or len(g[d]) < 70:
            continue
        x = g[d]
        pc = float(g[days[n - 1]]["close"].iloc[-1])
        o = float(x["open"].iloc[0])
        gap = 100 * (o / pc - 1)
        if not (5 <= o <= 100) or gap < 2 or gap > 60:           # > 60% is almost always a data/split artefact
            continue
        prev = [first[k] for k in days[max(0, n - 14):n]]
        mp = mean(prev) if prev else 0
        rvol = first[d] / mp if mp else 0
        if rvol < 1.5:
            continue
        p = gp.get(d)
        out.append(dict(sym=s, d=d, gap=gap, rvol=rvol, bars=to_b(x),
                        pm_high=float(p["high"].max()) if p is not None and len(p) else None,
                        pm_vol=float(p["volume"].sum()) if p is not None and len(p) else 0.0))
    return s, out


def gate(cands, idx, gap_min, rvol_min, pm_min=0):
    out = []
    for c in cands:
        d, bars = c["d"], c["bars"]
        if d not in idx or c["gap"] < gap_min or c["rvol"] < rvol_min or c["pm_vol"] < pm_min:
            continue
        o = bars[0].open
        for setup, (i, lvl, stop) in all_setups(bars, c["pm_high"]).items():
            if i + 1 >= len(bars):
                continue
            t = bars[i].time.astimezone(cal.ET) + timedelta(minutes=5)
            if t.hour * 60 + t.minute >= 11 * 60 + 30:
                continue
            st = bars[i].time
            ok = all((idx[d][ix].get(st) or (0, 1))[0] > (idx[d][ix].get(st) or (0, 1))[1] for ix in ("SPY", "QQQ"))
            q = idx[d]["QQQ"].get(st)
            if ok and q and 100 * (bars[i].close / o - 1) > 100 * (q[0] / idx[d]["QQQ_open"] - 1):
                out.append(dict(d=d, sym=c["sym"], setup=setup, i=i, stop=stop, bars=bars, hour=bars[i].time.astimezone(cal.ET).hour,
                                spy_up=idx[d]["SPY_up"], year=d.year))
    return out


def main():
    rows = []
    for gname in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{gname}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    syms = sorted(set(rows) - {"SPY", "QQQ"})
    t0 = time.time()
    cands, idx_raw, err = [], {}, 0
    with ThreadPoolExecutor(6) as ex:
        for s, res in ex.map(lambda s: _safe(s), ["SPY", "QQQ"] + syms):
            if res is None:
                err += 1
            elif s in ("SPY", "QQQ"):
                idx_raw[s] = res
            else:
                cands += res
    print("RESULT universe", len(syms), "no data", err, "stock-days with gap>=2% & rvol>=1.5:", len(cands),
          "minutes", round((time.time() - t0) / 60, 1), flush=True)
    idx = defaultdict(dict)
    for ix, days in idx_raw.items():
        for d, bars in days.items():
            vw = vwap(bars)
            idx[d][ix] = {b.time: (b.close, v) for b, v in zip(bars, vw)}
            idx[d][ix + "_open"] = bars[0].open
            if ix == "SPY":
                idx[d]["SPY_up"] = bars[-1].close > bars[0].open
    idx = {d: v for d, v in idx.items() if "SPY" in v and "QQQ" in v}
    print("RESULT test days", len(idx), min(idx), max(idx), flush=True)
    base = gate(cands, idx, 3, 2)
    print("RESULT signals passing all live gates", len(base), flush=True)
    for cost in (0.1, 0.25, 0.5):
        for st in ("orb5", "gapgo", "pullback", "vwap"):
            describe(f"cost {cost} {st:8s} 2R", portfolio([c for c in base if c["setup"] == st], 2, cost))
        describe(f"cost {cost} all four 2R", portfolio(base, 2, cost))
    rows = portfolio(base, 2, 0.25)
    for y in sorted({r["year"] for r in rows}):
        describe(f"year {y} all four", [r for r in rows if r["year"] == y])
        for st in ("orb5", "gapgo"):
            describe(f"year {y} {st}", portfolio([c for c in base if c["setup"] == st and c["year"] == y], 2, 0.25))
    for h in sorted({r["hour"] for r in rows}):
        describe(f"by hour {h}:00 ET", [r for r in rows if r["hour"] == h])
    describe("SPY up on the day", [r for r in rows if r["spy_up"]])
    describe("SPY down on the day", [r for r in rows if not r["spy_up"]])
    for pm in (50_000, 200_000, 1_000_000):
        cs = gate(cands, idx, 3, 2, pm)
        describe(f"pre-market volume >= {pm:,} all four", portfolio(cs, 2, 0.25))
        describe(f"pre-market volume >= {pm:,} orb5", portfolio([c for c in cs if c["setup"] == "orb5"], 2, 0.25))
    for g in (2, 3, 5):
        for rv in (1.5, 2, 3):
            cs = gate(cands, idx, g, rv)
            for tr in (1.5, 2, 3):
                rr = portfolio(cs, tr, 0.25)
                if rr:
                    R = [r["R"] for r in rr]
                    print("RESULT sens", f"gap>={g}% rvol>={rv} target {tr}R: n={len(R)} exp={mean(R):+.3f}R", flush=True)


def _safe(s):
    try:
        return collect(s)
    except Exception as e:
        print("RESULT skip", s, repr(e)[:80], flush=True)
        return s, None


if __name__ == "__main__":
    main()
