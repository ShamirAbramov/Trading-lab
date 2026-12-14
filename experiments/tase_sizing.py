"""Two checks on the Tel Aviv recent-record rule (~5 years, gap 1-6%, sell at the New York price else the close, 0.2%).
1. Honest choice of the record window: each year, pick the window (20/40/60/100 signals) that did best in the years
   before, and use it that year only.
2. Sizing: put more money on stocks with a strong recent record (1.5x when the last-60 average >= +0.3%, 0.5x when
   it is between 0 and +0.1%), and compare profit per shekel invested with the equal amount. Read-only research."""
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

WINDOWS = (20, 40, 60, 100)
rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date()))
rows = [r for r in rows if r["gap"] < 6.0]
hist = defaultdict(list)
for r in rows:
    h = hist[r["sym"]]
    for n in WINDOWS:
        r[f"roll{n}"] = mean(h[-n:]) if len(h) >= 20 else None
    h.append(r["close"])
years = sorted({r["day"][:4] for r in rows})


def kept(rs, n):
    return [r for r in rs if r[f"roll{n}"] is None or r[f"roll{n}"] >= 0]


tot = []
for y in years[1:]:
    past = [r for r in rows if r["day"][:4] < y]
    best = max(WINDOWS, key=lambda n: sum(r["tp100"] for r in kept(past, n)))
    cur = kept([r for r in rows if r["day"][:4] == y], best)
    tot += [r["tp100"] for r in cur]
    print("RESULT window", y, "picked", best, f"n={len(cur)} avg={mean(r['tp100'] for r in cur):+.3f}%", flush=True)
print("RESULT window honest total", f"n={len(tot)} avg={mean(tot):+.3f}%", flush=True)

k = kept(rows, 60)
for name, f in (("equal", lambda r: 1.0),
                ("strong 1.5x / weak 0.5x", lambda r: 1.5 if (r["roll60"] or 0) >= 0.3 else (0.5 if r["roll60"] is not None and r["roll60"] < 0.1 else 1.0))):
    w = [f(r) for r in k]
    pnl = sum(wi * r["tp100"] for wi, r in zip(w, k))
    per = {y: round(sum(f(r) * r["tp100"] for r in k if r["day"][:4] == y) / max(1e-9, sum(f(r) for r in k if r["day"][:4] == y)), 3) for y in years}
    print("RESULT sizing", name, f"money-weighted avg={pnl / sum(w):+.3f}% per shekel, total units={pnl:+.1f}", per, flush=True)
