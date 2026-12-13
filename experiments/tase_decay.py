"""Is the Tel Aviv gap edge fading? The improved rule (gap 1-6%, skip stocks with a negative EARLIER record, sell at
the New York price else the close, 0.2% cost) per quarter over ~5 years, and splits for 2026: weekday, buy vs short,
gap size, and whether the gap was bigger than the stock's normal drift. Read-only research."""
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_improve import signals  # noqa: E402
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def q(d):
    return f"{d[:4]}Q{(int(d[5:7]) - 1) // 3 + 1}"


def show(label, rows):
    if rows:
        print("RESULT", label, f"n={len(rows)} avg={mean(r['tp100'] for r in rows):+.3f}% win={100 * mean(r['tp100'] > 0 for r in rows):.0f}%", flush=True)


rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date()))
imp = [r for r in rows if r["gap"] < 6.0 and not (r["past"] is not None and r["past"] < 0)]
by = defaultdict(list)
for r in imp:
    by[q(r["day"])].append(r)
for k in sorted(by):
    show("quarter " + k, by[k])
y26 = [r for r in imp if r["day"] >= "2026"]
for wd in range(5):
    show(f"2026 weekday {wd}", [r for r in y26 if date.fromisoformat(r["day"]).weekday() == wd])
show("2026 buys", [r for r in y26 if r["long"]])
show("2026 shorts", [r for r in y26 if not r["long"]])
for lo, hi in ((1, 1.5), (1.5, 2), (2, 3), (3, 6)):
    show(f"2026 gap {lo}-{hi}", [r for r in y26 if lo <= r["gap"] < hi])
    show(f"all gap {lo}-{hi}", [r for r in imp if lo <= r["gap"] < hi])
for z in (1.0, 2.0):
    show(f"2026 gap_z>={z}", [r for r in y26 if r["gap_z"] >= z])
    show(f"2026 gap_z<{z}", [r for r in y26 if r["gap_z"] < z])
syms = sorted({r["sym"] for r in y26})
for s in syms:
    show(f"2026 {s}", [r for r in y26 if r["sym"] == s])
