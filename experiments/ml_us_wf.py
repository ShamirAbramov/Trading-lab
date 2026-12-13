"""Replay the live radar on ~60 days of 5-minute bars (most liquid US stocks) and run the walk-forward test of the
New York ML model (tradinglab/ml_us.py). Read-only research."""
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_us  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

t0 = time.time()
now = datetime.now(timezone.utc)
prov = YahooProvider(HttpClient())
syms = ml_us.liquid_symbols(prov, now.date(), int(os.environ.get("N", "600")))
print("RESULT symbols", len(syms), flush=True)
rows = ml_us.collect(prov, syms, now.date())
doc = ml_us.build(rows, now)
wf = doc["walk_forward"]
print("RESULT rows", len(rows), "days", doc["n_days"], doc["first_day"], doc["last_day"], "active", doc["active"], flush=True)
print("RESULT all R", round(mean(r["R"] for r in rows), 3), "win", round(100 * mean(r["y"] for r in rows), 1), flush=True)
print("RESULT first2h", Counter(r["grade_time"] for r in rows), flush=True)
print("RESULT wf", {k: v for k, v in wf.items() if k != "folds"}, flush=True)
for f in wf.get("folds", []):
    print("RESULT fold", f, flush=True)
m = doc.get("model") or {}
print("RESULT weights", dict(zip(doc["features"], [round(w, 3) for w in m.get("w", [])])), flush=True)
print("RESULT seconds", round(time.time() - t0), flush=True)
