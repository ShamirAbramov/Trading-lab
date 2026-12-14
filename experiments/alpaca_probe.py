"""Probe: are the Alpaca data keys set, and does the free plan give SIP pre-market volume (15-min delayed)?
Prints only yes/no and numbers, never the keys. Read-only (market-data host only)."""
import os
import sys
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.alpaca import AlpacaData  # noqa: E402

a = AlpacaData()
print("RESULT keys set:", a.available, flush=True)
if a.available:
    now = datetime.now(timezone.utc)
    start = now.replace(hour=9, minute=0, second=0, microsecond=0)         # 04:00 ET
    end = now - timedelta(minutes=16)
    for feed in ("sip", "iex"):
        try:
            b = a.bars(["AVGO", "MU", "LUV", "DELL", "AAPL"], "5Min", start, end, feed=feed)
            for s, rows in b.items():
                print("RESULT", feed, s, "bars", len(rows), "pre-market volume", int(sum(r.volume for r in rows)), flush=True)
        except Exception as e:
            print("RESULT", feed, "failed", type(e).__name__, str(e)[:120], flush=True)
    try:
        y = a.bars(["AAPL"], "1Min", now - timedelta(days=400), now - timedelta(days=399), feed="sip")
        print("RESULT 1-minute bars a year ago:", len(y["AAPL"]), flush=True)
    except Exception as e:
        print("RESULT history failed", type(e).__name__, str(e)[:120], flush=True)
