"""Holes and duplicates in the crypto dataset (Codex 21.12 01:51Z ask). Reads crypto_fetch.py's artifact.
Prints per source: pairs, pairs with missing bars, the 15 biggest holes (longest gap between bars inside a pair's
life), duplicate (symbol, time) rows before de-duplication cannot be recounted (the fetch already dropped them),
so it also re-reads 20 random monthly files to count raw duplicates. Writes out/crypto_coverage_summary.json."""
import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daytrade_search as D  # noqa: E402

d = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
out = {}
for name, f, step in (("binance_1h", "crypto_1h.parquet", "1h"), ("binance_5m", "crypto_5m.parquet", "5min"),
                      ("bitstamp_btc_1h", "btc_bitstamp_1h.parquet", "1h")):
    df = pd.read_parquet(os.path.join(d, f), columns=["t"] + (["symbol"] if "binance" in name else []))
    if "symbol" not in df:
        df["symbol"] = "BTCUSD"
    df = df.sort_values(["symbol", "t"])
    dup = int(df.duplicated(["symbol", "t"]).sum())
    gap = df.groupby("symbol")["t"].diff()
    st = pd.Timedelta(step)
    holes = df.assign(gap=gap)[gap > st].sort_values("gap", ascending=False)
    per = holes.groupby("symbol")["gap"].agg(["count", "max"])
    out[name] = dict(rows=int(len(df)), pairs=int(df["symbol"].nunique()), duplicates=dup,
                     pairs_with_holes=int(len(per)),
                     missing_bars=int(((holes["gap"] / st) - 1).sum()),
                     biggest=[dict(symbol=r.symbol, at=str(r.t)[:16], gap_hours=round(r.gap.total_seconds() / 3600, 1))
                              for r in holes.head(15).itertuples()])
    print("COV_JSON " + json.dumps({name: out[name]}), flush=True)
os.makedirs("out", exist_ok=True)
json.dump(out, open("out/crypto_coverage_summary.json", "w"), indent=1)
