"""Replay the ZEC limit trade of 22.12 22:30 UTC on Coinbase 5-minute candles (the book recorded a stop at 716.41 when
the 05:36 run started, after a 00:50-05:36 gap in runs, so the real stop bar was never seen)."""
import json, urllib.request
from datetime import datetime, timezone
H = {"User-Agent": "trading-lab paper research"}
def get(s, e):
    u = f"https://api.exchange.coinbase.com/products/ZEC-USD/candles?granularity=300&start={s}&end={e}"
    return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30).read())
rows = sorted(get("2026-12-22T22:25:00Z", "2026-12-23T05:40:00Z"), key=lambda r: r[0])
entry, stop, tgt = 807.9421, 807.9421 * 0.92, 807.9421 * 1.04
for r in rows:
    t = datetime.fromtimestamp(r[0], timezone.utc); lo, hi, op = r[1], r[2], r[3]
    if t < datetime(2026, 12, 22, 22, 25, tzinfo=timezone.utc):
        continue
    if lo <= stop:
        print("MP_JSON", json.dumps(dict(event="stop", bar=t.isoformat(), open=op, low=lo, fill=min(stop, op), stop=stop))); break
    if hi >= tgt:
        print("MP_JSON", json.dumps(dict(event="target", bar=t.isoformat(), fill=tgt))); break
else:
    print("MP_JSON", json.dumps(dict(event="none", bars=len(rows), last=rows[-1] if rows else None)))
