"""Raw Yahoo daily JSON tail for SPY/AAPL with the exact URL YahooProvider.daily builds: timestamps, closes,
adjclose, and what YahooProvider.parse keeps."""
import json, os, subprocess, sys, urllib.request
from datetime import date, datetime, timezone
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
sys.path.insert(0, os.getcwd())
from tradinglab.data.providers import YahooProvider  # noqa
from tradinglab.core import calendar as cal  # noqa
print("is_trading_day 22.12", cal.is_trading_day(date(2026, 12, 22)), cal.session(date(2026, 12, 22)))
y = YahooProvider()
for s in ("SPY", "AAPL"):
    p1 = int(datetime(2025, 11, 1, tzinfo=timezone.utc).timestamp()); p2 = int(datetime(2026, 12, 24, tzinfo=timezone.utc).timestamp())
    url = f"{y.BASE}{s}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplits&includePrePost=false"
    js = y._get(url)
    r = js["chart"]["result"][0]; q = r["indicators"]["quote"][0]; adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    for i in range(-3, 0):
        print(s, datetime.fromtimestamp(r["timestamp"][i], timezone.utc), {k: q[k][i] for k in q}, "adj", adj[i] if adj else None)
    print(s, "meta tz", r["meta"].get("exchangeTimezoneName"), "parsed tail", [b.time for b in y.parse(s, js, "1d").bars[-3:]])
