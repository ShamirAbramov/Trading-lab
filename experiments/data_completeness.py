"""How complete is our research data, in percent (owner 22.12 "באחוזים כמה המאגר שלנו שלם").
For each stored dataset: bars present / bars expected over each symbol's own covered span (exchange calendar), and how
much of the relevant universe it covers (delisted included where known). Reads the stored artifacts of runs
50704865822 (crypto), 50704868211 (New York 1-minute fixed list), 50710749590 (small-cap gap days), and fetches
Tel Aviv daily from Yahoo as the live code does. Prints MP_JSON lines."""
import json
import os
import subprocess
import sys
from datetime import date, datetime, timezone

subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import daytrade_search as D  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402


def emit(k, v):
    print("MP_JSON " + json.dumps({k: v}, default=str), flush=True)


def span_pct(df, step):
    """df: symbol, t (UTC). Per symbol, bars present / bars expected from its first to its last bar every `step`."""
    g = df.groupby("symbol")["t"].agg(["min", "max", "count"])
    exp = ((g["max"] - g["min"]) / pd.Timedelta(step)).astype(int) + 1
    return float(g["count"].sum() / exp.sum()), g, exp


cr = D.fetch("50704865822", "/tmp/cr", name="experiment-output")
for name, f, step in (("crypto_binance_5m", "crypto_5m.parquet", "5min"), ("crypto_binance_1h", "crypto_1h.parquet", "1h"),
                      ("btc_bitstamp_1h", "btc_bitstamp_1h.parquet", "1h")):
    df = pd.read_parquet(os.path.join(cr, f), columns=["t"] + (["symbol"] if "binance" in name else []))
    if "symbol" not in df:
        df["symbol"] = "BTCUSD"
    df["t"] = pd.to_datetime(df["t"], utc=True)
    df = df.drop_duplicates(["symbol", "t"])
    pct, g, exp = span_pct(df, step)
    per = (g["count"] / exp).sort_values()
    emit(name, dict(symbols=int(len(g)), first=str(g["min"].min()), last=str(g["max"].max()), bars=int(g["count"].sum()),
                    bars_complete_pct=round(100 * pct, 2), worst_symbols={k: round(100 * v, 1) for k, v in per.head(5).items()}))

fx = D.fetch("50704868211", "/tmp/fx")
m1 = pd.concat([pd.read_parquet(os.path.join(fx, f), columns=["symbol", "date", "m"])
                for f in os.listdir(fx) if f.startswith("min1_fixed_")])
m1["date"] = pd.to_datetime(m1["date"]).dt.date
first, last = m1.groupby("symbol")["date"].min(), m1.groupby("symbol")["date"].max()
expected_min = {}
for d in cal.trading_days(min(first), max(last)):
    s = cal.session(d)
    expected_min[d] = int((s[1] - s[0]).total_seconds() // 60) if s else 0
pres = m1.groupby("symbol").size()
exp = {s: sum(v for d, v in expected_min.items() if first[s] <= d <= last[s]) for s in pres.index}
days_have = m1.groupby("symbol")["date"].nunique()
days_exp = {s: sum(1 for d in expected_min if first[s] <= d <= last[s]) for s in pres.index}
per = {s: round(100 * pres[s] / exp[s], 1) for s in pres.index}
emit("ny_1m_fixed_list", dict(symbols=int(len(pres)), first=str(min(first)), last=str(max(last)),
                              minutes_complete_pct=round(100 * pres.sum() / sum(exp.values()), 2),
                              days_complete_pct=round(100 * days_have.sum() / sum(days_exp.values()), 2),
                              late_starters={s: str(first[s]) for s in first.index if first[s] > date(2016, 6, 1)},
                              lowest={k: v for k, v in sorted(per.items(), key=lambda x: x[1])[:6]}))
del m1

sg = D.fetch("50710749590", "/tmp/sg")
fs = [f for f in os.listdir(sg) if f.endswith(".parquet")]
for f in fs:
    x = pd.read_parquet(os.path.join(sg, f))
    cols = list(x.columns)
    info = dict(file=f, rows=int(len(x)), columns=cols[:10])
    if "symbol" in x:
        info["symbols"] = int(x["symbol"].nunique())
    if "date" in x:
        info["first"], info["last"] = str(x["date"].min()), str(x["date"].max())
        if "m" in x and "symbol" in x:
            per_day = x.groupby(["symbol", "date"]).size()
            info["bars_per_stock_day_median"] = float(per_day.median())
            info["stock_days"] = int(len(per_day))
            info["stock_days_complete_pct"] = round(100 * float((per_day >= 78).mean()), 2)
    emit("small_cap_" + f.replace(".parquet", ""), info)

from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
Dd = ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date(), days=7300)
ta = {s: v for s, v in Dd.items() if s.endswith(".TA")}
alld = sorted({b.time.date() for v in ta.values() for b in v})
cal_ta = set(d for d in alld if sum(1 for v in ta.values() if any(b.time.date() == d for b in v[:0])) >= 0)
union = set(alld)
res, tot_have, tot_exp = {}, 0, 0
for s, v in ta.items():
    if not v:
        res[s] = 0.0
        continue
    have = {b.time.date() for b in v if b.close and b.volume}
    a, b = min(have), max(have)
    exp_days = [d for d in union if a <= d <= b]
    tot_have, tot_exp = tot_have + len(have), tot_exp + len(exp_days)
    res[s] = round(100 * len(have) / max(len(exp_days), 1), 1)
emit("tel_aviv_daily_yahoo", dict(symbols=len(ta), pairs=len(ml_tase.PAIRS), first=str(alld[0]) if alld else None,
                                  last=str(alld[-1]) if alld else None,
                                  days_complete_pct=round(100 * tot_have / max(tot_exp, 1), 2),
                                  calendar="union of days any Tel Aviv pair traded (no official TASE calendar in code)",
                                  lowest={k: v for k, v in sorted(res.items(), key=lambda x: x[1])[:6]},
                                  universe_note="only the US-listed Israeli pairs the rule trades; survivors only"))
