"""Data quality of the Hugging Face minute dataset on 20 symbols vs Yahoo (read-only, nothing saved to the repo)."""
import os
import subprocess
import sys
import urllib.request
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.providers import YahooProvider  # noqa: E402

REPO = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
SYMS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "AMD", "NFLX", "JPM", "RIVN", "AFRM",
        "AAL", "DAL", "PLTR", "COIN", "GME", "SMCI", "BBBY"]
SPLITS = {"NVDA": "2024-06-10", "TSLA": "2022-08-25", "AAPL": "2020-08-31", "AMZN": "2022-06-06", "SMCI": "2024-10-01",
          "GME": "2022-07-22", "NFLX": "2025-11-17"}
yp = YahooProvider()
os.makedirs("/tmp/hf", exist_ok=True)


def p(*a):
    print("RESULT", *a, flush=True)


def ydaily(sym):
    js = yp._get(f"{yp.BASE}{sym}?period1=1451606400&period2=1793000000&interval=1d", ttl=0)
    r = js["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({"close": q["close"], "volume": q["volume"]},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").date)
    return df.dropna()


def y5m(sym):
    js = yp._get(f"{yp.BASE}{sym}?range=60d&interval=5m&includePrePost=true", ttl=0)
    r = js["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    return pd.DataFrame({"close": q["close"], "volume": q["volume"]},
                        index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()


tot = 0
for s in SYMS:
    path = f"/tmp/hf/{s}.parquet"
    try:
        req = urllib.request.Request(f"{REPO}data/stocks/1m/{s[0]}/{s}.parquet", headers={"User-Agent": "research"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            f.write(r.read())
    except Exception as e:
        p(s, "download error", e)
        continue
    size = os.path.getsize(path) / 1e6
    tot += size
    df = pd.read_parquet(path)
    ts = pd.to_datetime(df["ts"], utc=True)
    df = df.assign(ts=ts).sort_values("ts")
    et = df["ts"].dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    rth = (mins >= 570) & (mins < 960)
    dup = int(df["ts"].duplicated().sum())
    bad = int(((df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))).sum())
    nonpos = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    p(s, f"size {size:.1f}MB rows {len(df)} from {df['ts'].iloc[0]} to {df['ts'].iloc[-1]} dtype {df['ts'].dtype} "
         f"dup {dup} ohlc_bad {bad} nonpos {nonpos} zero_vol {float((df['volume'] == 0).mean()):.3f}")
    d = df.assign(date=et.dt.date, m=mins, rth=rth)
    rec = d[d["ts"] >= "2025-01-01"]
    pre = rec[rec["m"] < 570]
    post = rec[rec["m"] >= 960]
    days = rec.groupby("date")
    rthc = rec[rec["rth"]].groupby("date").size()
    p(s, f"2025+: days {days.ngroups} pre_bars/day {len(pre) / max(1, days.ngroups):.0f} post_bars/day {len(post) / max(1, days.ngroups):.0f} "
         f"earliest {int(rec['m'].min()) // 60:02d}:{int(rec['m'].min()) % 60:02d} latest {int(rec['m'].max()) // 60:02d}:{int(rec['m'].max()) % 60:02d} "
         f"rth bars median {int(rthc.median()) if len(rthc) else 0} days<370 {int((rthc < 370).sum())} pre_vol_share {pre['volume'].sum() / max(1, rec['volume'].sum()):.3f}")
    yrs = d.groupby(d["ts"].dt.year)["date"].nunique()
    p(s, "days per year", dict(yrs.tail(12)))
    dcl = d[d["rth"]].groupby("date").agg(close=("close", "last"), volume=("volume", "sum"))
    jumps = dcl["close"].pct_change().abs()
    big = jumps[jumps > 0.35]
    p(s, "daily moves >35%:", [(str(k), round(v * 100)) for k, v in big.items()][:8])
    try:
        yd = ydaily(s)
        j = dcl.join(yd, rsuffix="_y", how="inner")
        j["ratio"] = j["close"] / j["close_y"]
        j["vr"] = j["volume"] / j["volume_y"].replace(0, float("nan"))
        p(s, f"vs yahoo daily: days {len(j)} close ratio median {j['ratio'].median():.4f} p05 {j['ratio'].quantile(.05):.4f} "
             f"p95 {j['ratio'].quantile(.95):.4f} |diff|>0.5% days {int(((j['ratio'] - 1).abs() > 0.005).sum())} vol ratio median {j['vr'].median():.3f}")
        for y in (2016, 2019, 2022, 2024, 2026):
            jj = j[[x.year == y for x in j.index]]
            if len(jj):
                p(s, f"  {y}: close ratio {jj['ratio'].median():.4f} vol ratio {jj['vr'].median():.3f}")
        if s in SPLITS:
            sd = pd.Timestamp(SPLITS[s]).date()
            b = j[[x < sd for x in j.index]].tail(3)
            a = j[[x >= sd for x in j.index]].head(3)
            p(s, "split", SPLITS[s], "ratio before", list(b["ratio"].round(4)), "after", list(a["ratio"].round(4)),
              "hf close before", list(b["close"].round(2)), "after", list(a["close"].round(2)))
    except Exception as e:
        p(s, "yahoo daily error", e)
    try:
        y = y5m(s)
        m5 = df.set_index("ts").resample("5min").agg({"close": "last", "volume": "sum"}).dropna()
        j = m5.join(y, rsuffix="_y", how="inner")
        if len(j):
            jr = j[[(t.tz_convert("America/New_York").hour * 60 + t.tz_convert("America/New_York").minute) in range(570, 960) for t in j.index]]
            jp = j[[(t.tz_convert("America/New_York").hour * 60 + t.tz_convert("America/New_York").minute) < 570 for t in j.index]]
            p(s, f"vs yahoo 5m: overlap bars {len(j)} from {j.index[0]} to {j.index[-1]} rth |close diff| mean "
                 f"{((jr['close'] / jr['close_y'] - 1).abs().mean() * 100):.3f}% vol ratio median {(jr['volume'] / jr['volume_y'].replace(0, float('nan'))).median():.3f} "
                 f"pre bars {len(jp)} pre hf vol {int(jp['volume'].sum())} yahoo pre vol {int(jp['volume_y'].sum())}")
        else:
            p(s, "vs yahoo 5m: no overlap", m5.index[-1], y.index[0])
    except Exception as e:
        p(s, "yahoo 5m error", e)
    os.remove(path)
p("downloaded MB total", round(tot))
