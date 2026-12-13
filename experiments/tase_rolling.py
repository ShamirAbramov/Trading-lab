"""Skip a stock when its RECENT record is negative (last N signals, earlier days only) instead of its whole history?
Improved rule otherwise (gap 1-6%, sell at the New York price else the close, 0.2% cost). ~5 years. Read-only."""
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
for r in rows:                                   # rows are in date order; history = this stock's earlier closes
    h = hist[r["sym"]]
    for n in (20, 40, 60, 100):
        r[f"roll{n}"] = mean(h[-n:]) if len(h) >= min(n, 20) else None
    h.append(r["close"])
years = sorted({r["day"][:4] for r in rows})
for name in ("none", "past", "roll20", "roll40", "roll60", "roll100"):
    keep = [r for r in rows if name == "none" or r[name] is None or r[name] >= 0]
    per = {y: round(mean([r["tp100"] for r in keep if r["day"][:4] == y]), 3) for y in years if any(r["day"][:4] == y for r in keep)}
    print("RESULT", name, f"n={len(keep)} avg={mean(r['tp100'] for r in keep):+.3f}%", per, flush=True)
