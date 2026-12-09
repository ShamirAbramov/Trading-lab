"""Today's biggest US gainers: how much of the move was the opening gap vs. after the open, and when it happened."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import timezone
from zoneinfo import ZoneInfo
from tradinglab.data.providers import YahooProvider

IL = ZoneInfo("Asia/Jerusalem")
syms = sys.argv[1:] or "AVAV CHWY MOD MU COIN MSTR NU SNPS SMCI".split()
yp = YahooProvider()
for s in syms:
    try:
        b = yp.intraday(s, "5m", 5).bars
        day = b[-1].time.date()
        t = [x for x in b if x.time.date() == day]
        prev = [x for x in b if x.time.date() < day][-1].close
        o = t[0].open
        hi = max(t, key=lambda x: x.high)
        first2 = [x for x in t if (x.time - t[0].time).total_seconds() <= 7200]
        hi2 = max(x.high for x in first2)
        print(f"MOVE {s}: prev {prev:.2f} open {o:.2f} gap {100*(o/prev-1):+.1f}% | open->high {100*(hi.high/o-1):+.1f}% at "
              f"{hi.time.astimezone(IL):%H:%M} | open->last {100*(t[-1].close/o-1):+.1f}% | first2h high {100*(hi2/o-1):+.1f}% | bars {len(t)}")
    except Exception as e:
        print(f"MOVE {s}: fail {e}")
