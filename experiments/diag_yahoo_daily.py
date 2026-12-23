"""Which Yahoo daily request returns 22.12's candle now? Variants for SPY/AAPL/NVDA: period2 = end+1 day (current
code), period2 = now, range=1y, range=5d; also Stooq. Prints the last 3 candle dates and meta.regularMarketTime."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone, timedelta

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingLab/0.4"}


def get(url):
    req = urllib.request.Request(url, headers=H)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


now = int(time.time())
for s in ("SPY", "AAPL", "NVDA"):
    p1 = now - 400 * 86400
    end_plus = int(datetime(2026, 12, 24, tzinfo=timezone.utc).timestamp())
    for lab, url in (("p2=24.12 (code)", f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1={p1}&period2={end_plus}&interval=1d&events=div%2Csplits&includePrePost=false"),
                     ("p2=now", f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1={p1}&period2={now}&interval=1d&includePrePost=false"),
                     ("range=1y", f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?range=1y&interval=1d"),
                     ("range=5d", f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?range=5d&interval=1d"),
                     ("query2 p2=24.12", f"https://query2.finance.yahoo.com/v8/finance/chart/{s}?period1={p1}&period2={end_plus}&interval=1d&events=div%2Csplits&includePrePost=false")):
        try:
            j = get(url)["chart"]["result"][0]
            ts = j.get("timestamp") or []
            m = j["meta"]
            print(s, lab, [datetime.fromtimestamp(t, timezone.utc).strftime("%m-%d %H:%M") for t in ts[-3:]],
                  "rmt", datetime.fromtimestamp(m.get("regularMarketTime", 0), timezone.utc).strftime("%m-%d %H:%M"))
        except Exception as e:
            print(s, lab, "ERR", repr(e)[:100])
    try:
        with urllib.request.urlopen(urllib.request.Request(f"https://stooq.com/q/d/l/?s={s.lower()}.us&i=d", headers=H), timeout=30) as r:
            print(s, "stooq", r.read().decode().strip().splitlines()[-2:])
    except Exception as e:
        print(s, "stooq ERR", repr(e)[:80])
