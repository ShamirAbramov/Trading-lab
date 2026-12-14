"""New York right now: SPY/QQQ and the opening picks vs the previous close and VWAP (1m bars)."""
import datetime as dt
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.providers import YahooProvider  # noqa: E402

yp = YahooProvider()
for s in ["SPY", "QQQ", "RIVN", "AFRM", "AAL", "LUV", "SE", "DAL", "BIDU"]:
    try:
        js = yp._get(f"{yp.BASE}{s}?range=1d&interval=1m", ttl=0)
        r = js["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        m = r["meta"]
        rows = [(t, o, h, lo, c, v) for t, o, h, lo, c, v in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"]) if c]
        pv = sum((h + lo + c) / 3 * (v or 0) for _, _, h, lo, c, v in rows)
        vol = sum((v or 0) for *_, v in rows)
        vwap = pv / vol if vol else None
        last = rows[-1]
        prev = m.get("chartPreviousClose") or m.get("previousClose")
        print("RESULT", s, "time", dt.datetime.utcfromtimestamp(last[0]).strftime("%H:%M"), "open", round(rows[0][1], 2), "last", round(last[4], 2),
              "chg_vs_prev", round((last[4] / prev - 1) * 100, 2), "from_open", round((last[4] / rows[0][1] - 1) * 100, 2),
              "vwap", round(vwap, 2) if vwap else None, "above_vwap", last[4] > vwap if vwap else None, "vol", vol, flush=True)
    except Exception as e:
        print("RESULT", s, "error", e, flush=True)
