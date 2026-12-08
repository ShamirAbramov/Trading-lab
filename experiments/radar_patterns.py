"""Can the chart pattern BEFORE a breakout tell which breakouts work? Real 5-minute data (~58 sessions).
Entry is the live one: at the breakout candle (buy-stop at the level), stop 1.5 ATR, 2R target / close.
Step 1: each pattern feature split in thirds -> average R per third (all first-2-hour breakouts).
Step 2 (honest, walk-forward): learn on the FIRST half which thirds are good, build a pattern score,
        then test it only on the SECOND half (never seen) — alone and together with the 'breakout day' rule.
"""
import os
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_exits as rx  # noqa: E402
import radar_dayon as rd  # noqa: E402

FEATS = ["tight", "touches", "dryup", "higher_lows", "ext_vwap", "up_pct", "pull", "mins", "break_vol"]
HE = {"tight": "כיווץ לפני הפריצה", "touches": "נגיעות ברמה", "dryup": "ייבוש נפח לפני", "higher_lows": "שפלים עולים",
      "ext_vwap": "מרחק מ-VWAP", "up_pct": "עלייה ביום", "pull": "עומק התיקון", "mins": "דקות מהפתיחה",
      "break_vol": "נפח בנר הפריצה"}


def thirds(xs):
    s = sorted(xs)
    return s[len(s) // 3], s[2 * len(s) // 3]


def main():
    trades = rd.collect()
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    R = lambda t: t["res"]["T2"][0]
    print(f"breakouts {len(trades)} sessions {len(days)}", flush=True)
    for f in FEATS:
        a, b = thirds([t["feat"][f] for t in trades])
        g = [[t for t in trades if t["feat"][f] < a], [t for t in trades if a <= t["feat"][f] < b], [t for t in trades if t["feat"][f] >= b]]
        print(f"RESULT {f:12s} low(<{a:.2f}) {mean(R(t) for t in g[0]):+.3f} | mid {mean(R(t) for t in g[1]):+.3f} | "
              f"high(>={b:.2f}) {mean(R(t) for t in g[2]):+.3f}", flush=True)
    train = [t for t in trades if t["day"] < mid]
    test = [t for t in trades if t["day"] >= mid]
    rules = []
    for f in FEATS:
        a, b = thirds([t["feat"][f] for t in train])
        parts = {"low": lambda x, a=a: x < a, "mid": lambda x, a=a, b=b: a <= x < b, "high": lambda x, b=b: x >= b}
        best = max(parts, key=lambda k: mean([R(t) for t in train if parts[k](t["feat"][f])] or [-9]))
        avg = mean([R(t) for t in train if parts[best](t["feat"][f])])
        if avg > mean(R(t) for t in train) + 0.05:
            rules.append((f, best, parts[best]))
    print("RESULT learned on 1st half: " + ", ".join(f"{f}={k}" for f, k, _ in rules), flush=True)
    score = lambda t: sum(fn(t["feat"][f]) for f, _, fn in rules)
    won_before = rd.any_rule_flags(trades)
    for k in range(0, len(rules) + 1):
        for with_day in (False, True):
            sel = [t for t in test if score(t) >= k and (won_before[id(t)] if with_day else True)]
            if len(sel) >= 10:
                print(f"RESULT 2nd half (unseen) score>={k}{' + breakout day' if with_day else '':16s} n={len(sel):4d} "
                      f"meanR {mean(R(t) for t in sel):+.3f} win {100 * sum(R(t) > 0 for t in sel) / len(sel):4.1f}%", flush=True)


if __name__ == "__main__":
    main()
