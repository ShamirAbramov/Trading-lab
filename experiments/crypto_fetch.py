"""Crypto history for research (owner 21.12 "תבצע השלמת מאגר נתונים של 15 שנה אחורה בתחום המטבעות הדיגיטליים").

Free public sources only, no keys, no sign-up:
  1. Bitstamp BTC/USD hourly bars from its first trades (2011) via the public OHLC API -> btc_bitstamp_1h.parquet
     (the longest clean BTC series; Mt.Gox is gone and its data is not reliable).
  2. Binance public archives (data.binance.vision): monthly 1-hour klines for EVERY USDT spot pair the archive keeps,
     listed and delisted (LUNA, FTT, ... stay in the archive), so there is no survivorship bias. Leveraged tokens
     (UP/DOWN/BULL/BEAR) and stablecoin bases are left out. -> crypto_1h.parquet
  3. Binance 5-minute klines for the 50 pairs with the most dollar volume over their whole life (dead ones included)
     -> crypto_5m.parquet
Writes out/crypto_coverage.json: each symbol's first and last bar, number of missing hours inside its life.
Usage: crypto_fetch.py [--top5m 50] [--max-symbols N]
"""
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ARGS = sys.argv[1:]
UA = {"User-Agent": "trading-lab research"}
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
ARCH = "https://data.binance.vision/"
STABLE = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "DAI", "FDUSD", "USDS", "UST", "SUSD", "EUR", "GBP", "AUD", "TRY",
          "BRL", "RUB", "UAH", "NGN", "ZAR", "BIDR", "IDRT", "BKRW", "AEUR", "EURI", "USDSB", "PAXG", "XUSD", "USD1"}


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def get(url, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            if "404" in str(e):
                return None
            time.sleep(1 + 2 * a)
    return None


def s3_list(prefix):
    """Every key or sub-prefix under `prefix` in the public bucket listing (1000 per page)."""
    out, marker = [], ""
    while True:
        xml = get(f"{LIST}?delimiter=/&prefix={prefix}&marker={marker}")
        if xml is None:
            break
        x = xml.decode()
        keys = re.findall(r"<Key>([^<]+)</Key>", x) + re.findall(r"<Prefix>([^<]+)</Prefix>", x)[1:]
        out += keys
        if "<IsTruncated>true</IsTruncated>" not in x:
            break
        nm = re.findall(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = nm[0] if nm else keys[-1]
    return out


def kline_zip(key):
    raw = get(ARCH + key)
    if not raw:
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            txt = z.read(z.namelist()[0]).decode()
    except Exception:
        return None
    rows = [ln.split(",") for ln in txt.splitlines() if ln and ln[0].isdigit()]
    if not rows:
        return None
    a = np.array([[float(v) for v in r[:8]] for r in rows])
    t = a[:, 0]
    t = np.where(t > 1e14, t / 1000, t)                       # archives switched to microseconds in 2025
    return pd.DataFrame(dict(t=pd.to_datetime(t, unit="ms", utc=True), open=a[:, 1], high=a[:, 2], low=a[:, 3],
                             close=a[:, 4], volume=a[:, 5], qvol=a[:, 7]))


def binance(interval, symbols):
    keys = []
    with ThreadPoolExecutor(16) as ex:
        for sym, ks in zip(symbols, ex.map(lambda s: s3_list(f"data/spot/monthly/klines/{s}/{interval}/"), symbols)):
            keys += [(sym, k) for k in ks if k.endswith(".zip")]
    print(f"binance {interval}: {len(symbols)} symbols, {len(keys)} monthly files", flush=True)
    frames, t0 = [], time.time()
    with ThreadPoolExecutor(24) as ex:
        for n, ((sym, k), df) in enumerate(zip(keys, ex.map(lambda sk: kline_zip(sk[1]), keys))):
            if df is not None:
                df["symbol"] = sym
                frames.append(df)
            if n % 2000 == 0:
                print(f"  {interval} {n}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "t"]).sort_values(["symbol", "t"])
    for c in ("open", "high", "low", "close", "volume", "qvol"):
        df[c] = df[c].astype("float32")
    return df


def bitstamp():
    rows, start = [], 1313000000                               # Aug 2011
    end = int(time.time())
    while start < end:
        raw = get(f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=3600&limit=1000&start={start}")
        if not raw:
            print("bitstamp stopped at", start, flush=True)
            break
        data = json.loads(raw).get("data", {}).get("ohlc", [])
        if not data:
            start += 3600 * 1000
            continue
        rows += [(int(r["timestamp"]), float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
                  float(r["volume"])) for r in data]
        start = int(data[-1]["timestamp"]) + 3600
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).drop_duplicates("ts")
    df["t"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df.drop(columns="ts").sort_values("t")


def coverage(df, freq_h):
    out = {}
    for sym, g in df.groupby("symbol"):
        span = (g["t"].iloc[-1] - g["t"].iloc[0]).total_seconds() / 3600 / freq_h + 1
        out[sym] = dict(first=str(g["t"].iloc[0])[:16], last=str(g["t"].iloc[-1])[:16], bars=int(len(g)),
                        missing=int(span - len(g)), usd_volume_m=round(float(g["qvol"].sum()) / 1e6, 1))
    return out


def main():
    os.makedirs("out", exist_ok=True)
    cov = {}
    b = bitstamp()
    if len(b):
        b.to_parquet("out/btc_bitstamp_1h.parquet", index=False)
        cov["bitstamp_btc"] = dict(first=str(b["t"].iloc[0])[:16], last=str(b["t"].iloc[-1])[:16], bars=int(len(b)))
    print("BITSTAMP", cov.get("bitstamp_btc"), flush=True)
    syms = [p.rstrip("/").split("/")[-1] for p in s3_list("data/spot/monthly/klines/")]
    usdt = [s for s in syms if s.endswith("USDT") and s[:-4] not in STABLE
            and not re.search(r"(UP|DOWN|BULL|BEAR)USDT$", s)]
    if arg("--max-symbols"):
        usdt = usdt[:int(arg("--max-symbols"))]
    print(f"archive pairs {len(syms)}, usdt kept {len(usdt)}", flush=True)
    h1 = binance("1h", usdt)
    h1.to_parquet("out/crypto_1h.parquet", index=False)
    cov["binance_1h"] = coverage(h1, 1)
    last = h1["t"].max()
    cov["binance_1h_summary"] = dict(symbols=int(h1["symbol"].nunique()), rows=int(len(h1)),
                                     first=str(h1["t"].min())[:16], last=str(last)[:16],
                                     delisted=int(sum(1 for v in cov["binance_1h"].values()
                                                      if v["last"] < str(last - pd.Timedelta(days=40))[:16])))
    top = h1.groupby("symbol")["qvol"].sum().sort_values(ascending=False).head(int(arg("--top5m", 50))).index.tolist()
    del h1
    m5 = binance("5m", top)
    m5.to_parquet("out/crypto_5m.parquet", index=False)
    cov["binance_5m"] = coverage(m5, 1 / 12)
    json.dump(cov, open("out/crypto_coverage.json", "w"), indent=1)
    print("CRYPTO_JSON " + json.dumps(dict(bitstamp=cov.get("bitstamp_btc"), h1=cov["binance_1h_summary"],
                                           m5_symbols=top, m5_rows=int(len(m5)))), flush=True)


if __name__ == "__main__":
    main()
