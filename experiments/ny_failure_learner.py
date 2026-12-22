"""Learn from failures, New York day methods (owner 22.12 "אימון מסיבי ... מערכת שלומדת מהכשלונות").
PRE-REGISTERED 2026-12-22 ~15:50 UTC, before any result. The 12 live intraday strategies through the live Engine and cost
model on 5-minute bars from Hugging Face 1-minute data, 2022-01..2026-08 in half-years (base: hf_day12_oos.py).
Every trade gets features known at its entry bar (strategy, minutes since the open, weekday, gap at the open, move
since the open, distance from VWAP, 5-min ATR %, entry-bar volume vs the day's average so far, previous day's range,
risk % to the stop). Walk-forward by half-year: a gradient-boosted model trained on all earlier half-years predicts
each trade's R; a trade is taken only if the prediction is above 0. Checks: placebo trained on shuffled R (within each
half-year), random filters with the same kept share (200 draws), and money by month (research sizing, ₪20,000).
"Learns from failures" = test-period average month above unfiltered, above the 95th percentile of random filters,
and the placebo gains at most half as much.
CONFIRM MODE (--confirm, PRE-REGISTERED 2026-12-22 ~16:00 UTC, after the first run): symbols 1-50 of the day universe
train the model, symbols 51-110 (never used) are only tested, still walk-forward by half-year. PASS: kept trades on the
unseen symbols average above 0 R over 2023-2026, positive in at least 4 of the 7 half-years, above the 95th percentile
of random filters; and the shuffled-results placebo keeps under a third as many trades or its kept trades average <= 0 R.
CLEAN MODE (--clean, PRE-REGISTERED 2026-12-22 ~16:50 UTC, before its run): the Engine fills at the OPEN of the entry
bar, so the earlier runs leaked that bar's close/volume into the features (look-ahead). --clean builds every intraday
feature only from bars that closed BEFORE the entry bar (index < entry time); same model, same pass rules. Only a clean
pass counts; the earlier "passed" result is void.
Below: the original data loader.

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
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab", "lab/day_universe.json"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "scikit-learn", "numpy"], check=True)
import pandas as pd  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.backtest.research import research_risk  # noqa: E402
from tradinglab.config import Workspace  # noqa: E402
from tradinglab.core.bars import Bar, Series  # noqa: E402
from tradinglab.engine.engine import Engine  # noqa: E402
from tradinglab.strategies import DAY_STRATEGIES  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/data/stocks/1m/"
CONFIRM = "--confirm" in sys.argv
CLEAN = "--clean" in sys.argv
N = 110 if CONFIRM else (int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 50)
CHUNKS = [(f"{y}-{m:02d}-01", f"{y + (m == 7)}-{1 if m == 7 else 7:02d}-01") for y in range(2022, 2027) for m in (1, 7)][:-1]
CHUNKS[-1] = ("2026-01-01", "2026-09-01")
BUDGET_MIN = 105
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
        df = df[(df["ts"] >= pd.Timestamp("2021-12-01", tz="UTC")) & (df["ts"] < pd.Timestamp("2026-09-01", tz="UTC"))]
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

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
OUT = {}


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open("out/ny_failure_learner%s.json" % ("_clean" if CLEAN else ""), "w"), indent=1, default=str)
    print("MP_JSON " + json.dumps({k: v}, default=str), flush=True)


print("RESULT keys", sorted(next(iter(allt.values()))[0].keys()) if allt and next(iter(allt.values())) else None, flush=True)
frames = {s: pd.read_parquet(os.path.join(cache, f"{s}.parquet")) for s in ok}
day_cache = {}


def day_frame(sym, d):
    k = (sym, d)
    if k not in day_cache:
        o = frames[sym]
        day_cache[k] = o[o.index.date == d]
    return day_cache[k]


rows = []
names = sorted(allt)
for name, tr in allt.items():
    for t in tr:
        et = pd.Timestamp(t.get("entry_time") or t.get("entry_at"))
        et = et.tz_convert("America/New_York") if et.tzinfo else et.tz_localize("America/New_York")
        sym, R = t.get("symbol"), t.get("r_multiple")
        if R is None or sym not in frames:
            continue
        dfd = day_frame(sym, et.date())
        upto = dfd[dfd.index < et] if CLEAN else dfd[dfd.index <= et]
        if len(upto) < 1 and not CLEAN:
            continue
        o = frames[sym]
        prev = o[o.index.date < et.date()]
        pday = prev[prev.index.date == prev.index[-1].date()] if len(prev) else prev
        pc = pday["close"].iloc[-1] if len(pday) else np.nan
        tp = (upto["high"] + upto["low"] + upto["close"]) / 3
        vwap = (tp * upto["volume"]).sum() / max(upto["volume"].sum(), 1) if len(upto) else np.nan
        px = upto["close"].iloc[-1] if len(upto) else (pc if pc == pc else np.nan)
        rng_ = (prev["high"] - prev["low"]).tail(14).mean() if len(prev) else np.nan
        entry, stop = t.get("entry_price") or t.get("entry"), t.get("stop") or t.get("stop_price")
        rows.append(dict(train_sym=(syms.index(sym) < 50) if CONFIRM else True, test_sym=(syms.index(sym) >= 50) if CONFIRM else True,
                         strategy=names.index(name), R=float(R), pnl=float(t.get("pnl_ils") or 0), chunk=t["chunk"], t=et,
                         mins=(et.hour * 60 + et.minute) - 570, weekday=et.weekday(),
                         gap=(dfd["open"].iloc[0] / pc - 1) if pc == pc and pc else np.nan,
                         since_open=(px / dfd["open"].iloc[0] - 1) if len(upto) else np.nan,
                         vwap_dist=(px / vwap - 1) if len(upto) and vwap else np.nan,
                         atr5=rng_ / px if px else np.nan,
                         vol_ratio=(upto["volume"].iloc[-1] / max(upto["volume"].mean(), 1)) if len(upto) else np.nan,
                         prev_range=(pday["high"].max() / pday["low"].min() - 1) if len(pday) else np.nan,
                         risk_pct=abs(float(entry) - float(stop)) / float(entry) if entry and stop else np.nan))
df = pd.DataFrame(rows)
FE = ["strategy", "mins", "weekday", "gap", "since_open", "vwap_dist", "atr5", "vol_ratio", "prev_range", "risk_pct"]
ch = sorted(df["chunk"].unique())
emit("data", dict(trades=int(len(df)), chunks=ch, by_strategy={names[k]: dict(n=int(len(g)), meanR=round(float(g["R"].mean()), 3))
                                                              for k, g in df.groupby("strategy")}))


def walk(shuffle=False):
    g = df.copy()
    g["pred"] = np.nan
    rng = np.random.default_rng(5)
    for i, c in enumerate(ch):
        tr = g[(g["chunk"] < c) & g["train_sym"]]
        if tr["chunk"].nunique() < 2:
            continue
        y = tr["R"].values.copy()
        if shuffle:
            for cc in tr["chunk"].unique():
                idx = np.where(tr["chunk"].values == cc)[0]
                y[idx] = rng.permutation(y[idx])
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100, random_state=0)
        m.fit(tr[FE], y)
        te = (g["chunk"] == c) & g["test_sym"]
        g.loc[te, "pred"] = m.predict(g.loc[te, FE])
    return g[g["pred"].notna()]


def money(part):
    if part.empty:
        return dict(avg_month=0.0, n=0)
    mm = part.groupby(part["t"].dt.tz_localize(None).dt.to_period("M"))["pnl"].sum() / 20000
    first, last = part["t"].min().tz_localize(None).to_period("M"), part["t"].max().tz_localize(None).to_period("M")
    mm = mm.reindex(pd.period_range(first, last, freq="M"), fill_value=0.0)
    eq = (1 + mm).cumprod()
    return dict(avg_month=round(float(mm.mean()), 4), worst_month=round(float(mm.min()), 4),
                max_dd=round(float((eq / eq.cummax() - 1).min()), 3), n=int(len(part)), meanR=round(float(part["R"].mean()), 3))


def report(g, label):
    keep = g["pred"] > 0
    unf, fil = money(g), money(g[keep])
    rng = np.random.default_rng(1)
    rnd = []
    for _ in range(200):
        mask = pd.Series(False, index=g.index)
        for c, gc in g.groupby("chunk"):
            mask.loc[gc.index] = rng.random(len(gc)) < float((gc["pred"] > 0).mean())
        rnd.append(money(g[mask])["avg_month"])
    res = dict(unfiltered=unf, learned=fil, kept=round(float(keep.mean()), 3),
               random_filter_percentile=round(float((np.array(rnd) < fil["avg_month"]).mean()), 3),
               by_chunk={c: dict(n=int(len(gc)), all_R=round(float(gc["R"].mean()), 3),
                                 kept_R=round(float(gc.loc[gc["pred"] > 0, "R"].mean()), 3) if (gc["pred"] > 0).any() else None,
                                 skipped_R=round(float(gc.loc[gc["pred"] <= 0, "R"].mean()), 3) if (gc["pred"] <= 0).any() else None)
                         for c, gc in g.groupby("chunk")},
               kept_by_strategy={names[k]: round(float((gs["pred"] > 0).mean()), 2) for k, gs in g.groupby("strategy")})
    emit(label, res)
    return res


real, plac = report(walk(), "ny_real"), report(walk(True), "ny_placebo_shuffled")
gain = real["learned"]["avg_month"] - real["unfiltered"]["avg_month"]
pgain = plac["learned"]["avg_month"] - plac["unfiltered"]["avg_month"]
if CONFIRM:
    pos = sum(1 for x in real["by_chunk"].values() if (x["kept_R"] or -1) > 0)
    kr = real["learned"].get("meanR") or -1
    pk, pr = plac["learned"].get("n", 0), plac["learned"].get("meanR") or 0
    emit("confirm_verdict", dict(kept_meanR=kr, positive_half_years=pos, of=len(real["by_chunk"]),
                                 random_pct=real["random_filter_percentile"], placebo_kept=pk, placebo_meanR=pr,
                                 passed=bool(kr > 0 and pos >= 4 and real["random_filter_percentile"] >= 0.95
                                             and (pk < real["learned"]["n"] / 3 or pr <= 0))))
emit("verdict", dict(real_gain_per_month=round(gain, 4), placebo_gain_per_month=round(pgain, 4),
                     learns_from_failures=bool(gain > 0 and real["random_filter_percentile"] >= 0.95 and pgain <= gain / 2),
                     reaches_6pct=bool(real["learned"]["avg_month"] >= 0.06 and real["learned"].get("worst_month", -1) >= -0.20)))
