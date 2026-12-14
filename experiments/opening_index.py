"""Owner 14.12: "צריך לבדוק גם את המדדים נאסד״ק וכדומה". The opening setups on the index funds themselves:
SPY, QQQ, IWM, DIA and the 3x funds TQQQ, SPXL (5-minute bars, ~59 days, Yahoo). Every day (no gap filter),
long only, same rules as tradinglab/missed.py + gap-and-go skipped (no pre-market here). Targets 2R and 3R, else out
at the close. Costs 0.03% (index funds are very liquid) and 0.1%. First half of the days vs second half. Read-only.
"""
import os
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.missed import run_trade, signals  # noqa: E402

FUNDS = ("SPY", "QQQ", "IWM", "DIA", "TQQQ", "SPXL")


def main():
    prov = YahooProvider()
    for f in FUNDS:
        bars = prov.intraday(f, "5m", 59).bars
        days = defaultdict(list)
        for b in bars:
            days[b.time.astimezone(cal.ET).date()].append(b)
        ds = sorted(days)
        half = ds[len(ds) // 2]
        res = defaultdict(lambda: {"a": [], "b": []})
        for d in ds:
            day = days[d]
            if len(day) < 70:
                continue
            for s, (i, e, stop) in signals(day).items():
                risk = 100 * (1 - stop / e)
                if not (0.05 <= risk <= 6):
                    continue
                for k in (2, 3, 0):
                    r, how = run_trade(day, i, e, stop, e * (1 + k * risk / 100) if k else None)
                    for cost in (0.03, 0.1):
                        res[(s, k, cost)]["a" if d < half else "b"].append(((r - cost) / risk, r - cost))
        bh = 100 * (bars[-1].close / bars[0].open - 1)
        print("RESULT", f, "days", len(ds), f"buy-and-hold over the period {bh:+.1f}%", flush=True)
        for (s, k, cost), g in sorted(res.items(), key=lambda kv: -sum(x[1] for x in kv[1]["a"] + kv[1]["b"])):
            allx = g["a"] + g["b"]
            tgt = f"{k}R" if k else "close"
            print("RESULT", f, f"{s:8s} target {tgt:5s} cost {cost}", f"n={len(allx)} win={100 * mean(x[1] > 0 for x in allx):.0f}%",
                  f"avgR={mean(x[0] for x in allx):+.2f} sum%={sum(x[1] for x in allx):+.2f}",
                  f"| first avgR={mean(x[0] for x in g['a']) if g['a'] else 0:+.2f} second avgR={mean(x[0] for x in g['b']) if g['b'] else 0:+.2f}", flush=True)


if __name__ == "__main__":
    main()
