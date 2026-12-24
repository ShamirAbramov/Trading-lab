"""Why no Tel Aviv entry on 24.12: replay the robot's live_rows gap check (first 5-minute bar from 10:00 Israel, its
open vs the plan's implied price, 0.75%-4%) on Yahoo 5-minute bars for each planned stock."""
import json, urllib.request
from datetime import datetime, timezone, timedelta
H = {"User-Agent": "Mozilla/5.0 trading-lab research"}
IL = timezone(timedelta(hours=2))
for r in json.load(open("experiments/out/ta_plan_2026-12-24.json")):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{r['ta']}?range=1d&interval=5m"
    try:
        js = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30).read())
        res = js["chart"]["result"][0]; q = res["indicators"]["quote"][0]
        bars = [(datetime.fromtimestamp(ts, timezone.utc).astimezone(IL), q["open"][i], q["volume"][i]) for i, ts in enumerate(res["timestamp"])]
        day = [b for b in bars if b[0].hour >= 10 and b[1]]
        first = day[0] if day else None
        imp = r["implied_raw"] or r["implied"] * r["unit"]
        diff = 100 * (imp / first[1] - 1) if first else None
        hi = max(q["high"][i] for i, b in enumerate(bars) if b[0].hour >= 10 and q["high"][i]) if day else None
        lo = min(q["low"][i] for i, b in enumerate(bars) if b[0].hour >= 10 and q["low"][i]) if day else None
        last = [q["close"][i] for i, b in enumerate(bars) if q["close"][i]][-1] if day else None
        print("MP_JSON", json.dumps(dict(sym=r["symbol"], delayed_min=res["meta"].get("exchangeDataDelayedBy"), hi=hi, lo=lo, last=last,
              last_bar=bars[-1][0].strftime("%H:%M"), skip=r["skip"], first_bar=first[0].strftime("%H:%M") if first else None,
              open=first[1] if first else None, vol=first[2] if first else None, implied=round(imp, 2),
              gap_at_open=round(diff, 2) if diff is not None else None, in_range=(diff is not None and 0.75 <= abs(diff) < 4.0))))
    except Exception as e:
        print("MP_JSON", json.dumps(dict(sym=r["symbol"], error=repr(e)[:100])))
