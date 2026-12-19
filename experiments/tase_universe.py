"""Whole Tel Aviv market daily history (owner 19.12: "בתל אביב אנחנו רוצים את כל השוק גם"). Free sources only.

Ticker list, in order, from whatever answers: Wikipedia's TA-125 and TA-35 constituent tables (today's members),
plus Yahoo's search API probed by name prefixes for ".TA" equities (finds most listed shares, not delisted ones).
Prices: Yahoo daily OHLCV, all the history Yahoo keeps. Delisted Tel Aviv shares are mostly gone from Yahoo, so the
report says plainly how many names exist per year (survivor-only before ~today).
Outputs: out/tase_all_daily.parquet, out/tase_universe.json; prints UNIVERSE_JSON.
"""
import json
import os
import re
import string
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "lxml"], check=False)
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.providers import YahooProvider  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingLab/0.4"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def wiki():
    out, info = set(), {}
    for page in ("TA-125_Index", "TA-35_Index"):
        try:
            import io
            tabs = pd.read_html(io.StringIO(get(f"https://en.wikipedia.org/wiki/{page}")))
            n0 = len(out)
            for t in tabs:
                for c in t.columns:
                    if re.search(r"symbol|ticker", str(c), re.I):
                        for v in t[c].astype(str):
                            v = v.strip().upper().split()[0] if v.strip() else ""
                            if re.fullmatch(r"[A-Z0-9.]{1,10}", v):
                                out.add(v.replace(".TA", "") + ".TA")
            info[page] = len(out) - n0
        except Exception as e:
            info[page] = f"error {str(e)[:60]}"
    return out, info


def yahoo_search():
    out, calls, err = set(), 0, 0
    for a in string.ascii_uppercase + string.digits:
        for b in [""] + list(string.ascii_uppercase):
            q = a + b
            try:
                js = json.loads(get("https://query2.finance.yahoo.com/v1/finance/search?" + urllib.parse.urlencode(
                    dict(q=q, quotesCount=100, newsCount=0, region="IL", lang="en-US"))))
                calls += 1
                if calls <= 2:
                    print("search sample", q, [(x.get("symbol"), x.get("exchange")) for x in js.get("quotes", [])][:8], flush=True)
                for x in js.get("quotes", []):
                    s = x.get("symbol", "")
                    if (s.endswith(".TA") or x.get("exchange") == "TLV") and x.get("quoteType") in ("EQUITY", None):
                        out.add(s if s.endswith(".TA") else s + ".TA")
            except Exception:
                err += 1
            time.sleep(0.25)
        if err > 30 and not out:
            break
    return out, dict(calls=calls, errors=err)


def main():
    w, winfo = wiki()
    s, sinfo = yahoo_search()
    syms = sorted(w | s)
    print(f"tickers: wikipedia {len(w)} {winfo}, yahoo search {len(s)} {sinfo}, union {len(syms)}", flush=True)
    y = YahooProvider()
    parts, bad = [], []
    for i, sym in enumerate(syms):
        try:
            bars = y.daily(sym, date(1995, 1, 1), date.today() + timedelta(days=1)).bars
            parts.append(pd.DataFrame([dict(date=b.time.date().isoformat(), symbol=sym, open=b.open, high=b.high,
                                             low=b.low, close=b.close, volume=b.volume) for b in bars]))
        except Exception:
            bad.append(sym)
        if i % 100 == 0:
            print(f"  {i}/{len(syms)}", flush=True)
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    os.makedirs("out", exist_ok=True)
    rep = dict(tickers=len(syms), from_wikipedia=len(w), from_yahoo_search=len(s), wiki=winfo, search=sinfo,
               with_prices=int(d["symbol"].nunique()) if len(d) else 0, no_prices=len(bad))
    if len(d):
        d.to_parquet("out/tase_all_daily.parquet")
        d["year"] = d["date"].str[:4]
        rep["stocks_per_year"] = {k: int(v) for k, v in d.groupby("year")["symbol"].nunique().items()}
        last = d.groupby("symbol")["date"].max()
        rep["stopped_before_2026"] = int((last < "2026-01-01").sum())
        rep["rows"] = int(len(d))
    json.dump(rep, open("out/tase_universe.json", "w"), indent=1)
    print("UNIVERSE_JSON " + json.dumps(rep))


if __name__ == "__main__":
    main()
