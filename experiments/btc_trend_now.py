"""Today's BTC 50-day trend value as the crypto limit book will see it (Coinbase daily candles)."""
import json, urllib.request
from datetime import datetime, timezone, timedelta
end = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
url = (f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400&start={(end - timedelta(days=80)):%Y-%m-%dT%H:%M:%SZ}"
       f"&end={(end - timedelta(days=1)):%Y-%m-%dT%H:%M:%SZ}")
rows = sorted(json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "trading-lab paper research"})).read()), key=lambda r: r[0])
xs = [float(r[4]) for r in rows if datetime.fromtimestamp(r[0], timezone.utc) < end]
print("MP_JSON " + json.dumps(dict(days=len(xs), last=xs[-1], sma50=sum(xs[-50:]) / 50, on=xs[-1] > sum(xs[-50:]) / 50)))
