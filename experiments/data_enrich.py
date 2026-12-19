"""Enrich the data store (owner 19.12: "תמשוך היסטוריה על תל אביב לאימון", "תעשיר את המאגר שלנו").

Free sources only, read-only, no keys. Builds two daily tables and a coverage report:
  1. Tel Aviv dual-listed pairs (the live 14 + the 52 candidates of experiments/tase_more.py): Yahoo daily OHLCV of
     the .TA line and of the New York line, all the history Yahoo has; the New York line is cross-checked with
     Stooq where Stooq answers (close agreement within 0.5% on common days); coverage = days with a bar vs the
     Tel Aviv trading days of the pair's own span (union of all pairs' days).
  2. Market context, point in time (each value is that day's published close): VIX, 3-month and 10-year US rates,
     dollar index, the 11 US sector ETFs, SPY/QQQ/IWM, and the Tel Aviv indices TA-35 and TA-125.
Delisted Tel Aviv lines are kept when Yahoo still serves them; the report says which candidates had no data.
Outputs: out/tase_pairs_daily.parquet, out/context_daily.parquet, out/coverage.json; prints COVERAGE_JSON.
"""
import json
import os
import subprocess
import sys
from datetime import date, timedelta

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=False)
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.providers import StooqProvider, YahooProvider  # noqa: E402
from tradinglab.tase import PAIRS  # noqa: E402

CAND = ["FORTY", "MGIC", "KMDA", "CGEN", "EVGN", "ELLO", "ARBE", "BWAY", "NYAX", "KEN", "DRS", "PLUR", "BLRX",
        "CRNT", "SPNS", "NNOX", "INMD", "PLTK", "ITRN", "SILC", "CEVA", "RDWR", "CHKP", "WIX", "MNDY", "TARO",
        "SEDG", "INVZ", "ZIM", "GLBE", "PAYO", "CLBT", "NVCR", "ODD", "URGN", "KRNT", "MDWD", "ICCM", "ELTK",
        "RSKD", "HMNF", "TAT", "TATT", "MTLS", "ALAR", "SPRO", "GAMT", "STRS", "RADA", "MLNX", "CYBR", "FVRR"]
CONTEXT = {"^VIX": "vix", "^IRX": "rate_3m", "^TNX": "rate_10y", "DX-Y.NYB": "dollar", "SPY": "spy", "QQQ": "qqq",
           "IWM": "iwm", "XLK": "xlk", "XLF": "xlf", "XLE": "xle", "XLV": "xlv", "XLI": "xli", "XLY": "xly",
           "XLP": "xlp", "XLU": "xlu", "XLB": "xlb", "XLRE": "xlre", "XLC": "xlc", "TA35.TA": "ta35",
           "^TA125.TA": "ta125", "ILS=X": "usd_ils"}
START, END = date(1995, 1, 1), date.today() + timedelta(days=1)


def frame(series, **tags):
    rows = [dict(date=b.time.date().isoformat(), open=b.open, high=b.high, low=b.low, close=b.close,
                 volume=b.volume, **tags) for b in series.bars]
    return pd.DataFrame(rows)


def main():
    y, st = YahooProvider(), StooqProvider()
    pairs = dict(PAIRS)
    for c in CAND:
        pairs.setdefault(c, c + ".TA")
    parts, cov = [], {"pairs": {}, "context": {}}
    for us, ta in pairs.items():
        info = {"live": us in PAIRS}
        for leg, sym in (("ta", ta), ("us", us)):
            try:
                f = frame(y.daily(sym, START, END), pair=us, leg=leg, symbol=sym)
                parts.append(f)
                info[leg] = dict(first=f["date"].min(), last=f["date"].max(), rows=len(f))
            except Exception as e:
                info[leg] = dict(error=str(e)[:80])
        if "rows" in info.get("us", {}):
            try:
                s = frame(st.daily(us, START, END))
                a = parts[-1].set_index("date")["close"]
                b = s.set_index("date")["close"]
                common = a.index.intersection(b.index)
                agree = float(((a[common] / b[common] - 1).abs() < 0.005).mean()) if len(common) else None
                info["stooq_us"] = dict(common_days=int(len(common)), close_agree_0_5pct=round(agree, 4) if agree is not None else None)
            except Exception as e:
                info["stooq_us"] = dict(error=str(e)[:80])
        cov["pairs"][us] = info
        print(f"PAIR {us:6s} {json.dumps(info)}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    ta_days = sorted(d.loc[d["leg"] == "ta", "date"].unique())
    for us, info in cov["pairs"].items():
        t = d[(d["pair"] == us) & (d["leg"] == "ta")]
        if len(t):
            span = [x for x in ta_days if t["date"].min() <= x <= t["date"].max()]
            info["ta"]["coverage"] = round(len(set(t["date"])) / len(span), 4) if span else None
            info["ta"]["zero_volume_share"] = round(float((t["volume"] == 0).mean()), 4)
    os.makedirs("out", exist_ok=True)
    d.to_parquet("out/tase_pairs_daily.parquet")
    ctx = []
    for sym, name in CONTEXT.items():
        try:
            f = frame(y.daily(sym, START, END), name=name, symbol=sym)
            ctx.append(f)
            cov["context"][name] = dict(first=f["date"].min(), last=f["date"].max(), rows=len(f))
        except Exception as e:
            cov["context"][name] = dict(error=str(e)[:80])
    if ctx:
        pd.concat(ctx, ignore_index=True).to_parquet("out/context_daily.parquet")
    with_ta = [k for k, v in cov["pairs"].items() if "rows" in v.get("ta", {})]
    cov["summary"] = dict(pairs=len(pairs), pairs_with_ta_history=len(with_ta),
                          ta_rows=int((d["leg"] == "ta").sum()),
                          ta_first=min(v["ta"]["first"] for k, v in cov["pairs"].items() if k in with_ta) if with_ta else None,
                          median_ta_years=round(float(pd.Series([(pd.Timestamp(v["ta"]["last"]) - pd.Timestamp(v["ta"]["first"])).days / 365.25
                                                                 for k, v in cov["pairs"].items() if k in with_ta]).median()), 1) if with_ta else None,
                          no_data=[k for k in pairs if k not in with_ta])
    json.dump(cov, open("out/coverage.json", "w"), indent=1)
    print("COVERAGE_JSON " + json.dumps(dict(summary=cov["summary"], context=cov["context"])))


if __name__ == "__main__":
    main()
