"""Free Alpaca bars for the intraday study (owner 20.12: "מה עם העליות שקורות כל יום במניות, אי אפשר לנצל אותם?").

Runs in data-sources.yml (needs the Alpaca market-data keys; read-only market data, never the trading API).
  --part daily        : 1Day open/high/low/close/volume (split-adjusted) 2016-01 .. now for every symbol of the
                        survivorship-free daily dataset that ever passed the price/liquidity pre-filter.
                        -> out/daily_ohlc.parquet
  --part min5 --from YYYY --to YYYY [--daily-run RUN_ID]
                      : per trading day, 5-minute regular-session bars for (a) the up to 60 biggest gap-ups of
                        at least 4% (open vs prior close) among liquid names (price >= $5 at the prior close,
                        20-day median dollar volume >= $20M up to the prior day) and (b) 20 random liquid names
                        with a gap under 4% either way (seeded per day). The selection uses only the open and
                        earlier data. -> out/min5_<from>_<to>.parquet and out/min5_pick_<from>_<to>.parquet
Free plan: SIP history up to 15 minutes ago; end capped at now - 30 minutes.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tradinglab.data.alpaca import AlpacaData  # noqa: E402

ARGS = sys.argv[1:]
NY = ZoneInfo("America/New_York")


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def artifact(run_id, member, dest):
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == "data-sources-output"][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", "/tmp/a.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    with zipfile.ZipFile("/tmp/a.zip") as z:
        z.extract(member, dest)
    return os.path.join(dest, member)


def part_daily():
    import ai_daily_edge as E
    d = E.load_daily()
    syms = sorted(set(d["symbol"]) - {"SPY"}) + ["SPY"]
    del d
    al = AlpacaData()
    end = datetime.now(timezone.utc) - timedelta(minutes=30)
    start = datetime(2015, 12, 1, tzinfo=timezone.utc)
    rows, t0 = [], time.time()
    for k in range(0, len(syms), 100):
        chunk = syms[k:k + 100]
        try:
            bars = al.bars(chunk, "1Day", start, end)
        except Exception as e:
            print("chunk failed", k, str(e)[:80], flush=True)
            continue
        for s, bl in bars.items():
            for b in bl:
                rows.append((s, b.time.astimezone(NY).date(), b.open, b.high, b.low, b.close, b.volume))
        print(f"daily {k + len(chunk)}/{len(syms)} rows {len(rows)} calls {al.calls} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype("float32")
    df.to_parquet("out/daily_ohlc.parquet", index=False)
    print("FETCH_JSON " + json.dumps(dict(part="daily", symbols=int(df["symbol"].nunique()), rows=int(len(df)),
                                          first=str(df["date"].min().date()), last=str(df["date"].max().date()),
                                          calls=al.calls)), flush=True)


def picks(daily, y0, y1):
    O = daily.pivot(index="date", columns="symbol", values="open").sort_index()
    C = daily.pivot(index="date", columns="symbol", values="close").reindex_like(O)
    V = daily.pivot(index="date", columns="symbol", values="volume").reindex_like(O)
    dv = (C * V).rolling(20, min_periods=15).median().shift(1)
    liq = (C.shift(1) >= 5) & (dv >= 20e6)
    gap = O / C.shift(1) - 1
    out = []
    for t in O.index[(O.index.year >= y0) & (O.index.year <= y1)]:
        g, ok = gap.loc[t], liq.loc[t]
        ups = g[ok & (g >= 0.04) & (g <= 1.0)].sort_values(ascending=False).head(60)
        calm = g[ok & (g.abs() < 0.04)].index.tolist()
        rng = np.random.default_rng(int(t.strftime("%Y%m%d")))
        rnd = list(rng.choice(calm, size=min(20, len(calm)), replace=False)) if calm else []
        out += [(t, s, "gap", float(ups[s])) for s in ups.index] + [(t, s, "random", float(g[s])) for s in rnd]
    return pd.DataFrame(out, columns=["date", "symbol", "group", "gap"])


def part_min5():
    y0, y1 = int(arg("--from")), int(arg("--to"))
    path = arg("--daily-file") or artifact(arg("--daily-run"), "daily_ohlc.parquet", "/tmp/dly")
    daily = pd.read_parquet(path)
    pk = picks(daily, y0, y1)
    del daily
    pk.to_parquet(f"out/min5_pick_{y0}_{y1}.parquet", index=False)
    print(f"picks {len(pk)} days {pk['date'].nunique()}", flush=True)
    al = AlpacaData()
    cap = datetime.now(timezone.utc) - timedelta(minutes=30)
    rows, t0, fails = [], time.time(), 0
    for n, (t, grp) in enumerate(pk.groupby("date")):
        s = datetime(t.year, t.month, t.day, 13, 0, tzinfo=timezone.utc)
        e = min(datetime(t.year, t.month, t.day, 21, 5, tzinfo=timezone.utc), cap)
        if e <= s:
            continue
        try:
            bars = al.bars(grp["symbol"].tolist(), "5Min", s, e)
        except Exception as ex:
            fails += 1
            print("day failed", t.date(), str(ex)[:80], flush=True)
            continue
        for sym, bl in bars.items():
            for b in bl:
                rows.append((t, sym, b.time, b.open, b.high, b.low, b.close, b.volume))
        if n % 100 == 0:
            print(f"min5 {t.date()} days {n} rows {len(rows)} calls {al.calls} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows, columns=["date", "symbol", "t", "open", "high", "low", "close", "volume"])
    et = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    df = df[(mins >= 570) & (mins <= 955)].copy()
    df["m"] = (mins[df.index] - 570).astype("int16")                    # minutes after 9:30 ET, bar start
    df = df.drop(columns="t")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype("float32")
    df.to_parquet(f"out/min5_{y0}_{y1}.parquet", index=False)
    print("FETCH_JSON " + json.dumps(dict(part="min5", years=[y0, y1], days=int(df["date"].nunique()), rows=int(len(df)),
                                          pairs=int(df.groupby(["date", "symbol"]).ngroups), picked=int(len(pk)),
                                          failed_days=fails, calls=al.calls)), flush=True)


FIXED = ("SPY QQQ IWM DIA TQQQ SQQQ SPXL SPXS UPRO SOXL SOXS TNA TZA LABU LABD TSLL NVDL "
         "AAPL MSFT NVDA AMZN META GOOGL TSLA AMD NFLX AVGO JPM XOM BAC INTC MU COIN PLTR SMCI BA DIS UBER SHOP").split()


def part_fixed():
    """owner 21.12 "תבדוק כל נתיב אפשרי": 1-minute regular-session bars, year by year, for index ETFs, leveraged
    ETFs and big liquid stocks (the names scalpers trade). -> out/min1_fixed_<from>_<to>.parquet"""
    y0, y1 = int(arg("--from")), int(arg("--to"))
    syms = (arg("--symbols") or ",".join(FIXED)).split(",")
    al = AlpacaData()
    cap = datetime.now(timezone.utc) - timedelta(minutes=30)
    frames, t0 = [], time.time()
    for y in range(y0, y1 + 1):
        for mo in range(1, 13):
            s = datetime(y, mo, 1, tzinfo=timezone.utc)
            e = min(datetime(y + (mo == 12), mo % 12 + 1, 1, tzinfo=timezone.utc), cap)
            if e <= s:
                continue
            for k in range(0, len(syms), 10):
                try:
                    bars = al.bars(syms[k:k + 10], "1Min", s, e)
                except Exception as ex:
                    print("fixed failed", y, mo, k, str(ex)[:80], flush=True)
                    continue
                rows = [(sym, b.time, b.open, b.high, b.low, b.close, b.volume) for sym, bl in bars.items() for b in bl]
                if rows:
                    frames.append(pd.DataFrame(rows, columns=["symbol", "t", "open", "high", "low", "close", "volume"]))
            print(f"fixed {y}-{mo:02d} calls {al.calls} {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    et = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    keep = (mins >= 570) & (mins < 960)
    df = df[keep].copy()
    df["date"] = pd.to_datetime(et[keep].dt.date)
    df["m"] = (mins[keep] - 570).astype("int16")
    df = df.drop(columns="t")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype("float32")
    df.to_parquet(f"out/min1_fixed_{y0}_{y1}.parquet", index=False)
    print("FETCH_JSON " + json.dumps(dict(part="fixed", years=[y0, y1], symbols=int(df["symbol"].nunique()),
                                          rows=int(len(df)), days=int(df["date"].nunique()), calls=al.calls)), flush=True)


def part_smallgap():
    """owner 21.12 "יש סוחרים שמתפרנסים מזה": the retail day-trader's favourite, small-cap gappers. From the
    survivorship-free close/volume dataset, every name with a prior raw close of $1-$20 and a 20-day median dollar
    volume >= $0.5M; Alpaca daily OHLC for them; then per day 5-minute bars for the up to 20 biggest gap-ups >= 20%
    (group "gap") and 10 random such names with a gap under 4% (group "random").
    -> out/daily_ohlc.parquet, out/min5_pick_small_<from>_<to>.parquet, out/min5_small_<from>_<to>.parquet"""
    import ai_daily_edge as E
    y0, y1 = int(arg("--from")), int(arg("--to"))
    os.environ.setdefault("US_DAILY_PARQUET", "")
    path = artifact(E.ART_RUN, "us_daily.parquet", "/tmp/usd")
    d = pd.read_parquet(path, columns=["date", "symbol", "close_raw", "volume"])
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize() if getattr(
        pd.to_datetime(d["date"]).dt, "tz", None) is not None else pd.to_datetime(d["date"]).dt.normalize()
    d = d.drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"])
    d["dv"] = (d["close_raw"] * d["volume"]).groupby(d["symbol"]).transform(lambda x: x.rolling(20, min_periods=15).median())
    ok = d[(d["close_raw"].between(1, 20)) & (d["dv"] >= 5e5) & (d["date"].dt.year >= y0 - 1)]
    syms = sorted(set(ok["symbol"]))
    del d, ok
    print(f"smallcap candidates {len(syms)}", flush=True)
    al = AlpacaData()
    end = min(datetime(y1 + 1, 1, 1, tzinfo=timezone.utc), datetime.now(timezone.utc) - timedelta(minutes=30))
    rows = []
    for k in range(0, len(syms), 100):
        try:
            bars = al.bars(syms[k:k + 100], "1Day", datetime(y0 - 1, 11, 1, tzinfo=timezone.utc), end)
        except Exception as e:
            print("chunk failed", k, str(e)[:80], flush=True)
            continue
        rows += [(s, b.time.astimezone(NY).date(), b.open, b.high, b.low, b.close, b.volume)
                 for s, bl in bars.items() for b in bl]
    daily = pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    daily["date"] = pd.to_datetime(daily["date"])
    daily.to_parquet("out/daily_ohlc.parquet", index=False)
    O = daily.pivot(index="date", columns="symbol", values="open").sort_index()
    C = daily.pivot(index="date", columns="symbol", values="close").reindex_like(O)
    V = daily.pivot(index="date", columns="symbol", values="volume").reindex_like(O)
    dv = (C * V).rolling(20, min_periods=15).median().shift(1)
    pc = C.shift(1)
    liq = (pc >= 1) & (pc <= 20) & (dv >= 5e5)
    gap = O / pc - 1
    out = []
    for t in O.index[(O.index.year >= y0) & (O.index.year <= y1)]:
        g, okk = gap.loc[t], liq.loc[t]
        ups = g[okk & (g >= 0.20) & (g <= 3.0)].sort_values(ascending=False).head(20)
        calm = g[okk & (g.abs() < 0.04)].index.tolist()
        rng = np.random.default_rng(int(t.strftime("%Y%m%d")))
        rnd = list(rng.choice(calm, size=min(10, len(calm)), replace=False)) if calm else []
        out += [(t, s, "gap", float(ups[s])) for s in ups.index] + [(t, s, "random", float(g[s])) for s in rnd]
    pk = pd.DataFrame(out, columns=["date", "symbol", "group", "gap"])
    pk.to_parquet(f"out/min5_pick_small_{y0}_{y1}.parquet", index=False)
    print(f"picks {len(pk)} gappers {int((pk['group'] == 'gap').sum())} days {pk['date'].nunique()}", flush=True)
    cap = datetime.now(timezone.utc) - timedelta(minutes=30)
    rows = []
    for n, (t, grp) in enumerate(pk.groupby("date")):
        s = datetime(t.year, t.month, t.day, 13, 0, tzinfo=timezone.utc)
        e = min(datetime(t.year, t.month, t.day, 21, 5, tzinfo=timezone.utc), cap)
        try:
            bars = al.bars(grp["symbol"].tolist(), "5Min", s, e)
        except Exception as ex:
            print("day failed", t.date(), str(ex)[:80], flush=True)
            continue
        rows += [(t, sym, b.time, b.open, b.high, b.low, b.close, b.volume) for sym, bl in bars.items() for b in bl]
        if n % 200 == 0:
            print(f"small {t.date()} rows {len(rows)} calls {al.calls}", flush=True)
    df = pd.DataFrame(rows, columns=["date", "symbol", "t", "open", "high", "low", "close", "volume"])
    et = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    df = df[(mins >= 570) & (mins <= 955)].copy()
    df["m"] = (mins[df.index] - 570).astype("int16")
    df.drop(columns="t").to_parquet(f"out/min5_small_{y0}_{y1}.parquet", index=False)
    print("FETCH_JSON " + json.dumps(dict(part="smallgap", years=[y0, y1], symbols=len(syms), picks=int(len(pk)),
                                          rows=int(len(df)), calls=al.calls)), flush=True)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    {"daily": part_daily, "min5": part_min5, "fixed": part_fixed, "smallgap": part_smallgap}[arg("--part")]()
