"""Does the Tel Aviv gap rule do differently by the market's direction (TA-125 regime known that morning)?

Same signals and costs as tase_params.py (tuned live rule from 15.12: gap 0.75-4%, stop 3x the normal move, history
filter 20/0). Regime from ta_index.regime() on TA-125 closes up to the day BEFORE the trade. Read-only research.
"""
import bisect
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tase_params import keep, result, signals  # noqa: E402
from tradinglab import ml_tase, ta_index  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

TUNED = dict(min_gap=0.75, max_gap=4.0, window=20, cutoff=0.0, stop=3.0)
now = datetime.now(timezone.utc)
yp = YahooProvider(HttpClient())
rows = [r for r in signals(ml_tase.fetch(yp, now.date())) if keep(r, TUNED)]
print("RESULT signals kept", len(rows), rows[0]["day"], rows[-1]["day"], flush=True)
bars = yp.daily("^TA125.TA", now.date() - timedelta(days=7 * 365), now.date()).bars
T = [(b.time.date().isoformat(), b.close) for b in bars if b.close]
days = [d for d, _ in T]
print("RESULT TA-125 days", len(T), T[0][0] if T else None, flush=True)


def morning(day):
    i = bisect.bisect_left(days, day)              # closes strictly before the trade day
    c = [x[1] for x in T[:i]]
    if len(c) < 51:
        return None, None, None
    return ta_index.regime(c), 100 * (c[-1] / c[-2] - 1), 100 * (c[-1] / c[-6] - 1)


groups = defaultdict(list)
for r in rows:
    rg, d1, d5 = morning(r["day"])
    if rg is None:
        continue
    x = result(r, TUNED)
    side = "long" if r["long"] else "short"
    b1 = "up>0.5" if d1 > 0.5 else "down<-0.5" if d1 < -0.5 else "flat"
    for k in [("all",), ("regime", rg), ("regime-side", rg, side), ("regime-year", rg, r["day"][:4]), ("prevday", b1),
              ("prevday-side", b1, side), ("5day", "up>2" if d5 > 2 else "down<-2" if d5 < -2 else "mid")]:
        groups[k].append(x)
for k in sorted(groups):
    v = groups[k]
    print("RESULT", " ".join(k), f"n={len(v)} avg={mean(v):+.3f}% win={100 * sum(a > 0 for a in v) / len(v):.0f}% sum={sum(v):+.1f}%",
          flush=True)
