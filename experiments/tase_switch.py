"""On/off switch for the whole Tel Aviv strategy: trade only while the strategy's own last N trades (all stocks,
earlier days only) average >= 0, after the recent-record stock filter (last 60). ~5 years. Read-only research."""
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_improve import signals  # noqa: E402
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date()))
rows = [r for r in rows if r["gap"] < 6.0]
hist = defaultdict(list)
kept = []
for r in rows:
    h = hist[r["sym"]]
    ok = not (len(h) >= 20 and mean(h[-60:]) < 0)
    h.append(r["close"])
    if ok:
        kept.append(r)
years = sorted({r["day"][:4] for r in kept})
by_day = defaultdict(list)
for r in kept:
    by_day[r["day"]].append(r)
for N in (0, 30, 60, 100, 200):
    done, taken = [], []
    for d in sorted(by_day):
        on = N == 0 or len(done) < N or mean(x["tp100"] for x in done[-N:]) >= 0
        if on:
            taken += by_day[d]
        done += by_day[d]                       # the switch keeps watching the paper results even while off
    per = {y: (sum(1 for r in taken if r["day"][:4] == y), round(mean([r["tp100"] for r in taken if r["day"][:4] == y] or [0]), 3)) for y in years}
    print("RESULT switch N", N, f"n={len(taken)} avg={mean(r['tp100'] for r in taken):+.3f}% total={sum(r['tp100'] for r in taken):+.1f}%", per, flush=True)
