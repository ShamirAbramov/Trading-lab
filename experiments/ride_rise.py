"""Ride the rise with the WHOLE position (fits a ₪20,000 account): same breakouts, but a wider stop so a
position of 1/3 of the account (₪6,667) is the full trade. Measured in % of the position per trade, net of costs.
Exits: wide stop 2/3/5%, target +3/+5% or the close. Confirmed (live A) vs unconfirmed (start of the rise)."""
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_dayon as rd  # noqa: E402

V = {}
for sp in (2, 3, 5):
    for tp in (3, 5, None):
        V[f"S{sp}T{tp or 'C'}"] = dict(stop_pct=sp, target_pct=tp)


def main():
    trades = rd.collect(V)
    flags = rd.any_rule_flags(trades)
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    groups = {"CONFIRMED": [t for t in trades if flags[id(t)]],
              "START (unconfirmed, first 60m)": [t for t in trades if not flags[id(t)] and t["mins"] <= 60]}
    print(f"sessions {len(days)}")
    for g, sel in groups.items():
        for name, kw in V.items():
            pct = [(t["day"], t["res"][name][0] * kw["stop_pct"]) for t in sel]   # R x stop% = % of position
            r = [x for _, x in pct]
            h1 = [x for d, x in pct if d < mid]
            h2 = [x for d, x in pct if d >= mid]
            if not r:
                continue
            ok = h1 and h2 and mean(h1) > 0 and mean(h2) > 0
            print(f"RESULT {g:32s} stop {kw['stop_pct']}% target {str(kw['target_pct'])+'%' if kw['target_pct'] else 'close':5s} "
                  f"n={len(r):4d} avg {mean(r):+.3f}%/trade win {100*sum(x > 0 for x in r)/len(r):4.1f}% "
                  f"₪@6,667: {66.67*sum(r):+8.0f} | 1st {mean(h1) if h1 else 0:+.3f} 2nd {mean(h2) if h2 else 0:+.3f}"
                  f"{'  <== holds' if ok else ''}", flush=True)


if __name__ == "__main__":
    main()
