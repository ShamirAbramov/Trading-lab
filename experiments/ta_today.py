"""Tel Aviv today: TA-35 / TA-125 vs the previous close, intraday path, and breadth over the TA-125 names."""
import os
import sys
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab import missed  # noqa: E402

yp = YahooProvider()
for sym in ("TA35.TA", "^TA125.TA"):
    try:
        js = yp._get(f"{yp.BASE}{sym}?range=5d&interval=5m", ttl=0)
        r = js["chart"]["result"][0]
        m = r["meta"]
        q = r["indicators"]["quote"][0]
        ts = r["timestamp"]
        import datetime as dt
        today = [(dt.datetime.utcfromtimestamp(t), c, h, lo) for t, c, h, lo in zip(ts, q["close"], q["high"], q["low"]) if c and dt.datetime.utcfromtimestamp(t).date() == dt.date(2026, 12, 14)]
        prev = m.get("chartPreviousClose")
        days = sorted({dt.datetime.utcfromtimestamp(t).date() for t in ts})
        closes = {}
        for t, c in zip(ts, q["close"]):
            if c:
                closes[dt.datetime.utcfromtimestamp(t).date()] = c
        print("RESULT", sym, "daily closes", {str(k): round(v, 2) for k, v in closes.items()}, flush=True)
        if today:
            o = today[0][1]
            hi = max(x[2] for x in today if x[2])
            lo = min(x[3] for x in today if x[3])
            pc = closes[days[-2]] if len(days) > 1 else prev
            print("RESULT", sym, "prev", round(pc, 2), "first", round(o, 2), "last", round(today[-1][1], 2), today[-1][0], "hi", round(hi, 2), "lo", round(lo, 2), "chg", round((today[-1][1] / pc - 1) * 100, 2), flush=True)
            for t, c, h, l in today[::6]:
                print("RESULT path", sym, t.strftime("%H:%M"), round(c, 2), flush=True)
    except Exception as e:
        print("RESULT", sym, "error", e, flush=True)
home = tempfile.mkdtemp()
names = missed.tase_tickers(home)
print("RESULT names", len(names), flush=True)


def chg(s):
    js = yp._get(f"{yp.BASE}{s}?range=5d&interval=1d", ttl=0)
    q = js["chart"]["result"][0]["indicators"]["quote"][0]["close"]
    q = [x for x in q if x]
    return (q[-1] / q[-2] - 1) * 100 if len(q) >= 2 else None


got = {s: r for s, (ok, r) in pmap(chg, names, workers=8).items() if ok and r is not None}
up = sum(1 for v in got.values() if v > 0)
dn = sum(1 for v in got.values() if v < 0)
print("RESULT breadth up", up, "down", dn, "of", len(got), flush=True)
srt = sorted(got.items(), key=lambda kv: kv[1])
print("RESULT worst", [(k, round(v, 1)) for k, v in srt[:6]], flush=True)
print("RESULT best", [(k, round(v, 1)) for k, v in srt[-6:]], flush=True)
for s in ("ESLT.TA", "ICL.TA"):
    print("RESULT", s, round(got.get(s, 0), 2), flush=True)
