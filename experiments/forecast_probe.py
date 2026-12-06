"""Probe free analyst-forecast / earnings-surprise / news sources reachable from GitHub runners."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.context import H  # noqa: E402

http = HttpClient()
YH = {"User-Agent": H["User-Agent"], "Accept": "application/json"}


def show(name, url, headers=H):
    try:
        raw = http.get(url, headers=headers).decode()
        print(f"OK {name}: {len(raw)}B {raw[:1500]}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:200]}")


for s in ("AAPL", "DOGZ"):
    show(f"{s} target", f"https://api.nasdaq.com/api/analyst/{s}/targetprice")
    show(f"{s} ratings", f"https://api.nasdaq.com/api/analyst/{s}/ratings")
    show(f"{s} forecast", f"https://api.nasdaq.com/api/analyst/{s}/earnings-forecast")
    show(f"{s} surprise", f"https://api.nasdaq.com/api/company/{s}/earnings-surprise")
    show(f"{s} estmom", f"https://api.nasdaq.com/api/analyst/{s}/estimate-momentum")
    show(f"{s} yahoo qs", f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{s}?modules=financialData,recommendationTrend,upgradeDowngradeHistory,earningsTrend", YH)
for d in ("2024-02-01", "2025-07-30"):
    show(f"calendar {d}", f"https://api.nasdaq.com/api/calendar/earnings?date={d}")
show("yahoo search news", "https://query1.finance.yahoo.com/v1/finance/search?q=AAPL&newsCount=5&quotesCount=0", YH)
