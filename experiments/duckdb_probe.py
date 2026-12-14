"""DuckDB vs the current loader (urllib + pandas) on the Hugging Face minute files: same rows? how fast? bytes read?
DuckDB reads only the needed columns / row groups over HTTP range requests. Prints 'DB {json}'."""
import io
import json
import subprocess
import sys
import time
import urllib.request

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "duckdb"], check=True)
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
SYMS = ["AAPL", "MSFT", "NVDA", "AMD", "TSLA", "PLTR", "SOFI", "RIVN", "AFRM", "DAL", "ZS", "CRWD", "SNOW", "SHOP",
        "ROKU", "COIN", "MARA", "UPST", "DKNG", "U"]
START, END = "2023-01-01", "2026-10-24"


def url(s):
    return f"{BASE}data/stocks/1m/{s[0]}/{s}.parquet"


def via_pandas(s):
    t = time.time()
    raw = urllib.request.urlopen(urllib.request.Request(url(s), headers={"User-Agent": "research"}), timeout=300).read()
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df.ts >= pd.Timestamp(START, tz="UTC")) & (df.ts < pd.Timestamp(END, tz="UTC"))]
    return df.reset_index(drop=True), time.time() - t, len(raw)


con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")


def via_duckdb(s):
    t = time.time()
    df = con.execute(f"SELECT ts, open, high, low, close, volume FROM read_parquet('{url(s)}') "
                     f"WHERE ts >= TIMESTAMPTZ '{START} 00:00:00+00' AND ts < TIMESTAMPTZ '{END} 00:00:00+00' ORDER BY ts").df()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df, time.time() - t


if __name__ == "__main__":
    tp = td = 0.0
    same = 0
    for s in SYMS:
        try:
            a, t1, nb = via_pandas(s)
            b, t2 = via_duckdb(s)
        except Exception as e:  # noqa: BLE001
            print("DB " + json.dumps(dict(sym=s, error=str(e)[:200])), flush=True)
            continue
        eq = len(a) == len(b) and (a.close.to_numpy() == b.close.to_numpy()).all() and (a.ts.to_numpy() == b.ts.to_numpy()).all()
        same += int(eq)
        tp += t1
        td += t2
        print("DB " + json.dumps(dict(sym=s, rows=len(a), file_mb=round(nb / 1e6, 1), pandas_s=round(t1, 2),
                                      duckdb_s=round(t2, 2), identical=bool(eq))), flush=True)
    print("DB " + json.dumps(dict(total_pandas_s=round(tp, 1), total_duckdb_s=round(td, 1), identical=same, of=len(SYMS))))
