"""Exit when the breakout ENDS instead of at a fixed target. Same real 5-minute data, same entries (the live A rule:
first 2 hours, after any breakout already won today, entry at the break, stop 1.5 ATR). Exit variants:
  T2 (live)            fixed target 2R
  LOWBREAK after 1R    once +1R, sell at the first 5-min close below the previous candle's low
  LOWBREAK from start  same, from the first candle
  EMA9 after 1R        once +1R, sell at the first close below the 9-candle average
  EMA9 from start
  T2 then LOWBREAK     sell half at 2R, the rest at the first close below the previous low
  HOLD to close        no target
"""
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_dayon as rd  # noqa: E402

V = {"LOWBREAK after 1R": dict(end="lowbreak", arm_r=1.0), "LOWBREAK from start": dict(end="lowbreak", arm_r=0.0),
     "EMA9 after 1R": dict(end="ema9", arm_r=1.0), "EMA9 from start": dict(end="ema9", arm_r=0.0),
     "T2 then LOWBREAK": dict(target=2.0, partial=0.5, end="lowbreak", arm_r=2.0), "HOLD to close": dict()}


def main():
    trades = rd.collect(V)
    flags = rd.any_rule_flags(trades)
    a = [t for t in trades if flags[id(t)]]
    days = sorted({t["day"] for t in a})
    mid = days[len(days) // 2]
    print(f"A trades {len(a)} sessions {len(days)}", flush=True)
    for name in ["T2"] + list(V):
        r = [t["res"][name][0] for t in a]
        h1 = [t["res"][name][0] for t in a if t["day"] < mid]
        h2 = [t["res"][name][0] for t in a if t["day"] >= mid]
        w = [x for x in r if x > 0]
        print(f"RESULT {name:20s} meanR {mean(r):+.3f} win {100 * len(w) / len(r):4.1f}% avg win {mean(w) if w else 0:+.2f}R "
              f"best {max(r):+.2f}R | 1st {mean(h1):+.3f} 2nd {mean(h2):+.3f} | ILS@500 total {500 * sum(r):+.0f}", flush=True)


if __name__ == "__main__":
    main()
