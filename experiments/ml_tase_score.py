"""Check live scoring of the Tel Aviv ML model on real data: for each pair, score the last session's real open
(in shekels, as the live row stores it) and print the probability and the gap the model read. Read-only."""
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

now = datetime.now(timezone.utc)
prov = YahooProvider(HttpClient())
doc = ml_tase.build(ml_tase.fetch(prov, now.date()), now)
for us, ta in ml_tase.PAIRS.items():
    try:
        T = prov.daily(ta, now.date() - timedelta(days=20), now.date() + timedelta(days=1)).bars
    except Exception as e:
        print("RESULT", us, "no data", e)
        continue
    last = T[-1]
    unit = 100.0 if last.close > 500 else 1.0
    r = ml_tase.score(doc, prov, us, last.time.date().isoformat(), last.open / unit)
    print("RESULT", us, last.time.date(), "open", round(last.open / unit, 2), "->",
          None if not r else dict(prob=r["prob"], gap=r["x"]["gap_abs"], long=r["x"]["long"], vol=r["x"]["vol20"]), flush=True)
