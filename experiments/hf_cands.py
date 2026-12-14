"""Shard of the opening-momentum out-of-sample test on the Hugging Face minute data (read in place, nothing kept).

Args: SHARD NSHARDS. Universe: the dataset's SP500 + NAS100 + MID_CAP + SMALL_CAP lists (members as of 10.2026:
survivorship bias, stated in the report). Period 2023-01-01 .. 2026-08-31, never used to build the setups (they were
built on Yahoo 9.2026-12.2026). For each stock-day with open $5-100, gap >= 2% and first-candle RVOL >= 1.5 it keeps
the regular-session 5-minute bars plus the real pre-market high and volume. Shard 0 also keeps SPY and QQQ.
Output: out/cands_SHARD.json.gz (artifact)."""
import csv
import gzip
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START, END = pd.Timestamp("2022-12-01", tz="UTC"), pd.Timestamp("2026-09-01", tz="UTC")
TEST_FROM = pd.Timestamp("2023-01-01").date()
shards, nsh = [int(x) for x in sys.argv[1].split(",")], int(sys.argv[2])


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


syms = []
for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
    rows = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
    head = [c.lower() for c in rows[0]]
    col = head.index("symbol") if "symbol" in head else 0
    syms += [r[col].strip().upper() for r in rows[1:] if r and r[col].strip()]
syms = sorted(set(syms))
for shard in shards:
    mine = [s for i, s in enumerate(syms) if i % nsh == shard]
    if shard == 0:
        mine = ["SPY", "QQQ"] + [s for s in mine if s not in ("SPY", "QQQ")]
    print("RESULT universe", len(syms), "this shard", len(mine), flush=True)


    def bars5(df):
        df = df[(df["ts"] >= START) & (df["ts"] < END)]
        if df.empty:
            return None
        d = df.set_index(df["ts"].dt.tz_convert("America/New_York"))
        o = d.resample("5min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        mins = o.index.hour * 60 + o.index.minute
        o["m"] = mins
        o["date"] = o.index.date
        return o[(mins >= 240) & (mins < 960)]


    out = {"index": {}, "cands": [], "stats": {}}
    t0 = time.time()
    n_ok = n_err = 0
    for s in mine:
        try:
            df = pd.read_parquet(io.BytesIO(get(f"{BASE}data/stocks/1m/{s[0] if s[0].isalpha() else '0-9'}/{s}.parquet")),
                                 columns=["ts", "open", "high", "low", "close", "volume"])
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            b = bars5(df)
            del df
            if b is None or b.empty:
                continue
            reg = b[b["m"] >= 570]
            pre = b[b["m"] < 570]
            days = sorted(reg["date"].unique())
            g = {d: x for d, x in reg.groupby("date")}
            gp = {d: x for d, x in pre.groupby("date")}
            if s in ("SPY", "QQQ"):
                out["index"][s] = {str(d): [[int(t.timestamp()), r.open, r.high, r.low, r.close, r.volume]
                                            for t, r in g[d].iterrows()] for d in days if d >= TEST_FROM}
                n_ok += 1
                continue
            first = {d: float(g[d]["volume"].iloc[0]) for d in days}
            for n, d in enumerate(days):
                if d < TEST_FROM or n < 6:
                    continue
                x = g[d]
                if len(x) < 70:
                    continue
                pc = float(g[days[n - 1]]["close"].iloc[-1])
                o = float(x["open"].iloc[0])
                gap = 100 * (o / pc - 1)
                if not (5 <= o <= 100) or gap < 2:
                    continue
                prev = [first[k] for k in days[max(0, n - 14):n]]
                mp = sum(prev) / len(prev) if prev else 0
                rvol = first[d] / mp if mp else 0
                if rvol < 1.5:
                    continue
                p = gp.get(d)
                out["cands"].append(dict(
                    sym=s, d=str(d), gap=round(gap, 2), rvol=round(rvol, 2), pc=pc,
                    pm_high=float(p["high"].max()) if p is not None and len(p) else None,
                    pm_vol=float(p["volume"].sum()) if p is not None and len(p) else 0.0,
                    pm_dollar=float((p["close"] * p["volume"]).sum()) if p is not None and len(p) else 0.0,
                    bars=[[int(t.timestamp()), r.open, r.high, r.low, r.close, r.volume] for t, r in x.iterrows()]))
            n_ok += 1
        except Exception as e:
            n_err += 1
            if n_err <= 10:
                print("RESULT error", s, repr(e)[:120], flush=True)
    print("RESULT done ok", n_ok, "errors", n_err, "cands", len(out["cands"]), "minutes", round((time.time() - t0) / 60, 1), flush=True)
    os.makedirs("out", exist_ok=True)
    with gzip.open(f"out/cands_{shard}.json.gz", "wt") as f:
        json.dump(out, f)
    print("RESULT saved MB", round(os.path.getsize(f"out/cands_{shard}.json.gz") / 1e6, 1), flush=True)
