"""Which Tel Aviv index symbols does Yahoo serve (free, no sign-up)? Daily history length and last closes."""
import datetime as dt
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.providers import YahooProvider  # noqa: E402

yp = YahooProvider()
C = ["TA35.TA", "^TA35.TA", "^TA125.TA", "TA125.TA", "^TA90.TA", "TA90.TA", "^TA-90.TA", "TA-90.TA",
     "^TABANK.TA", "TA-BANKS.TA", "^TA-BANKS.TA", "^TABANKS.TA", "TA-BANKS5.TA", "^TA-BANKS5.TA", "TABANK.TA",
     "^TASME60.TA", "TA-SME60.TA", "^TA-SME60.TA", "^TAREAL.TA", "TA-REAL-ESTATE.TA", "^TA-TECH.TA", "TA-TECH.TA",
     "^TELBOND.TA", "^TA-OILGAS.TA", "^TAALL.TA", "^TASE.TA", "^TA100.TA", "TA100.TA", "^TA-INSUR.TA"]
for s in C:
    try:
        js = yp._get(f"{yp.BASE}{s}?range=10y&interval=1d", ttl=0)
        r = js["chart"]["result"][0]
        ts = r.get("timestamp") or []
        cl = [x for x in r["indicators"]["quote"][0]["close"] if x]
        print("RESULT ok", s, r["meta"].get("longName") or r["meta"].get("shortName"), "n", len(cl),
              "from", dt.datetime.utcfromtimestamp(ts[0]).date() if ts else None,
              "last", [round(x, 2) for x in cl[-3:]], flush=True)
    except Exception as e:
        print("RESULT no", s, str(e)[:80], flush=True)
