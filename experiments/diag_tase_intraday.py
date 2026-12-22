"""Diagnostic (read-only, 22.12): does Yahoo 5-minute data for Tel Aviv stocks load on a runner today?
tase.json shows no live rows on 21.12 and 22.12 (15-18.12 had them). Prints what the live step sees."""
import sys, traceback, os
sys.path.insert(0, os.getcwd())
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from tradinglab.data.providers import YahooProvider
yp = YahooProvider()
for s in ("ESLT.TA", "FORTY.TA", "ICL.TA", "NVMI.TA"):
    try:
        bars = yp.intraday(s, "5m", 2).bars
        il = ZoneInfo("Asia/Jerusalem")
        today = [b for b in bars if b.time.astimezone(il).date() == datetime.now(il).date()]
        print(s, "bars", len(bars), "today", len(today), today[0] if today else None, flush=True)
    except Exception:
        print(s, "ERROR", traceback.format_exc()[-600:], flush=True)
