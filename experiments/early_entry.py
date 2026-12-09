"""Can we enter BEFORE the day is confirmed (the moves we missed on 9.12: MU +11% in the first 90 min)?
Same 60-day replay, live entry/stop/2R exit. Looks only at breakouts taken while NO breakout of the day had closed
as a winner yet (what the live A rule skips), split by strength filters. A filter counts only if it is positive
in BOTH halves with n >= 30 — otherwise it is noise from searching many slices."""
import os
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_dayon as rd  # noqa: E402


def main():
    trades = rd.collect()
    flags = rd.any_rule_flags(trades)
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    early = [t for t in trades if not flags[id(t)]]
    conf = [t for t in trades if flags[id(t)]]
    print(f"sessions {len(days)} breakouts {len(trades)} unconfirmed {len(early)} confirmed {len(conf)}", flush=True)

    def rep(name, sel):
        if not sel:
            print(f"RESULT {name:40s} n=0")
            return
        r = [t["res"]["T2"][0] for t in sel]
        h1 = [t["res"]["T2"][0] for t in sel if t["day"] < mid]
        h2 = [t["res"]["T2"][0] for t in sel if t["day"] >= mid]
        ok = len(sel) >= 30 and h1 and h2 and mean(h1) > 0 and mean(h2) > 0
        print(f"RESULT {name:40s} n={len(r):4d} meanR={mean(r):+.3f} win={100*sum(x > 0 for x in r)/len(r):4.1f}% "
              f"ILS@500={500*sum(r):+7.0f} | 1st {mean(h1) if h1 else 0:+.3f} ({len(h1)}) 2nd {mean(h2) if h2 else 0:+.3f} ({len(h2)})"
              f"{'  <== holds' if ok else ''}", flush=True)
    rep("CONFIRMED (live A, reference)", conf)
    rep("UNCONFIRMED all", early)
    for m in (30, 60):
        for rv in (3, 5, 10):
            for up in (3, 5, 8):
                sel = [t for t in early if t["mins"] <= m and (t.get("rvol") or 0) >= rv and (t.get("up") or 0) >= up]
                rep(f"unconf first{m}m rvol>={rv} up>={up}%", sel)
    for g in (-99, 2, 5):
        sel = [t for t in early if t["gap"] < 2 and t["gap"] >= g] if g < 2 else [t for t in early if t["gap"] >= g]
        rep(f"unconf gap {'<2%' if g < 2 else '>=' + str(g) + '%'}", sel)


if __name__ == "__main__":
    main()
