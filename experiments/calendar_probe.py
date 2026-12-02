"""Probe free event calendars (earnings, economic events) reachable from GitHub runners."""
import json
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.http import HttpClient  # noqa: E402

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
     "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
http = HttpClient()
d = date.today() + timedelta(days=1)
for name, url in (("earnings", f"https://api.nasdaq.com/api/calendar/earnings?date={d}"),
                  ("economic", f"https://api.nasdaq.com/api/calendar/economicevents?date={d}")):
    try:
        j = json.loads(http.get(url, headers=H).decode())
        rows = (j.get("data") or {}).get("rows") or []
        print(f"OK {name}: {len(rows)} rows; keys={list(rows[0].keys()) if rows else None}; sample={rows[:3]}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:200]}")
