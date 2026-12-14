"""Out-of-sample test of the 12 intraday engine strategies on the Hugging Face minute data (nothing stored).

Each strategy alone, with its fixed live parameters, through the same Engine and the live cost model (IBKR fixed
commission, 2 bps slippage, 5 bps on stops, 25 bps FX), research risk (per-trade sizing only, no portfolio brakes),
on 5-minute regular-session bars built from the 1-minute file. Universe: the live day universe (lab/day_universe.json,
today's most traded names: survivorship + recency bias), first N names. Period 2024-01 .. 2026-08 in half-year chunks
(the strategies were last evaluated on Yahoo's 59 days, 9-12.2026, so this period is unseen)."""
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from copy import deepcopy
from statistics import mean
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.backtest.research import research_risk  # noqa: E402
from tradinglab.config import Workspace  # noqa: E402
from tradinglab.core.bars import Bar, Series  # noqa: E402
from tradinglab.engine.engine import Engine  # noqa: E402
from tradinglab.strategies import DAY_STRATEGIES  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/data/stocks/1m/"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
CHUNKS = [("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"), ("2025-01-01", "2025-07-01"),
          ("2025-07-01", "2026-01-01"), ("2026-01-01", "2026-09-01")]
BUDGET_MIN = 130
t0 = time.time()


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


syms = json.load(open("lab/day_universe.json"))["symbols"][:N]
cache = tempfile.mkdtemp()
ok = []
for s in syms:
    try:
        df = pd.read_parquet(io.BytesIO(get(f"{BASE}{s[0] if s[0].isalpha() else '0-9'}/{s}.parquet")),
                             columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df[(df["ts"] >= pd.Timestamp("2023-12-01", tz="UTC")) & (df["ts"] < pd.Timestamp("2026-09-01", tz="UTC"))]
        d = df.set_index(df["ts"].dt.tz_convert("America/New_York"))
        o = d.resample("5min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        m = o.index.hour * 60 + o.index.minute
        o = o[(m >= 570) & (m < 960)]
        o = o[(o["low"] > 0) & (o["high"] >= o[["open", "close"]].max(axis=1)) & (o["low"] <= o[["open", "close"]].min(axis=1))]
        if len(o) > 1000:
            o.to_parquet(os.path.join(cache, f"{s}.parquet"))
            ok.append(s)
    except Exception as e:
        print("RESULT skip", s, repr(e)[:80], flush=True)
print("RESULT symbols with data", len(ok), "of", len(syms), "minutes", round((time.time() - t0) / 60, 1), flush=True)

ws = Workspace(tempfile.mkdtemp())
cfg = ws.engine_config("day")
cfg.risk = research_risk(cfg.risk)
print("RESULT costs", cfg.costs.commission_name, json.dumps({k: v for k, v in cfg.costs.__dict__.items() if isinstance(v, (int, float, str))})[:300], flush=True)
allt = defaultdict(list)
for a, b in CHUNKS:
    if (time.time() - t0) / 60 > BUDGET_MIN:
        print("RESULT time budget reached before chunk", a, flush=True)
        break
    pre = pd.Timestamp(a, tz="America/New_York") - pd.Timedelta(days=30)        # warm-up for indicators
    series = []
    for s in ok:
        o = pd.read_parquet(os.path.join(cache, f"{s}.parquet"))
        o = o[(o.index >= pre) & (o.index < pd.Timestamp(b, tz="America/New_York"))]
        if len(o) < 200:
            continue
        bars = [Bar(t.to_pydatetime(), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume))
                for t, r in zip(o.index, o.itertuples())]
        series.append(Series(s, "5m", bars, source="huggingface-syncster", adjusted=True))
    start_t = pd.Timestamp(a, tz="America/New_York").to_pydatetime()
    for name in DAY_STRATEGIES:
        t1 = time.time()
        e = Engine(deepcopy(cfg), [(name, {})], [s.symbol for s in series])
        e.feed(series)
        e.close_all("end_of_data")
        tr = [t for t in e.trades if str(t.get("entry_time") or t.get("entry_at") or "") >= start_t.isoformat()[:10]]
        allt[name] += [dict(t, chunk=a) for t in tr]
        R = [t["r_multiple"] for t in tr if t.get("r_multiple") is not None]
        print("RESULT chunk", a, f"{name:16s}", f"n={len(tr)} meanR={mean(R) if R else 0:+.3f} pnl={sum(t['pnl_ils'] for t in tr):+,.0f} ILS",
              f"({time.time() - t1:.0f}s)", flush=True)
    del series
import random  # noqa: E402
for name, tr in allt.items():
    R = [t["r_multiple"] for t in tr if t.get("r_multiple") is not None]
    if not R:
        print("RESULT total", name, "no trades", flush=True)
        continue
    w = [x for x in R if x > 0]
    random.seed(1)
    boots = sorted(mean(random.choices(R, k=len(R))) for _ in range(1000))
    pnl = sum(t["pnl_ils"] for t in tr)
    pos_chunks = sum(1 for c in {t["chunk"] for t in tr} if sum(t["pnl_ils"] for t in tr if t["chunk"] == c) > 0)
    print("RESULT total", f"{name:16s}", f"n={len(R)} win={100 * len(w) / len(R):.0f}% meanR={mean(R):+.3f} CI95=[{boots[25]:+.3f}, {boots[975]:+.3f}]",
          f"pnl={pnl:+,.0f} ILS positive half-years {pos_chunks}/{len({t['chunk'] for t in tr})}", flush=True)
print("RESULT keys of a trade", sorted(next(iter(allt.values()))[0].keys()) if allt and next(iter(allt.values())) else None, flush=True)
