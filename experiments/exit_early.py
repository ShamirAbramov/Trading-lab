"""Exit BEFORE the close (owner, 9.12). Part 1: exactly what today's alerts did afterwards, on 5-min bars.
Part 2: the same exit ideas on all confirmed (live A) breakouts of the last ~58 sessions, live entry and stop:
  T2 (live: stop / 2R / close), quick % targets (+0.75/+1/+1.5/+2%), time exits (30/60/90 min), 1R target,
  trailing stop 1 ATR after +1R. Per variant: avg R and avg % of the position, win %, both halves, ₪ at 1/3 account."""
import os
import sys
from statistics import mean
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import radar_dayon as rd  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
TODAY = [("MU", "17:43", 731.96, 719.96, 755.90), ("CMG", "17:43", 40.20, 39.775, 40.99),
         ("CHWY", "17:48", 26.54, 25.88, 27.84), ("AVAV", "17:55", 136.54, 133.05, 143.53),
         ("NU", "18:01", 13.005, 12.877, 13.20)]


def part1():
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    prov = YahooProvider(HttpClient())
    for sym, hhmm, entry, stop, tgt in TODAY:
        b = prov.intraday(sym, "5m", 2).bars
        day = b[-1].time.date()
        t = [x for x in b if x.time.date() == day and x.time.astimezone(IL).strftime("%H:%M") >= hhmm]
        if not t:
            print(f"TODAY {sym}: no bars")
            continue
        hit_stop = next((x for x in t if x.low <= stop), None)
        hit_tgt = next((x for x in t if x.high >= tgt), None)
        best = max(t, key=lambda x: x.high)
        before_stop = [x for x in t if not hit_stop or x.time < hit_stop.time] or t[:1]
        best_bs = max(before_stop, key=lambda x: x.high)
        f = lambda v: f"{100 * (v / entry - 1):+.2f}%"
        print(f"TODAY {sym} in {hhmm} ${entry}: best {f(best.high)} at {best.time.astimezone(IL):%H:%M} | best before any stop "
              f"{f(best_bs.high)} at {best_bs.time.astimezone(IL):%H:%M} | stop {'HIT ' + hit_stop.time.astimezone(IL).strftime('%H:%M') if hit_stop else 'not hit'}"
              f" | 2R target {'HIT' if hit_tgt else 'not hit'} | close {f(t[-1].close)}", flush=True)


V = {"T1": dict(target=1.0), "P0.75": dict(target_pct=0.75), "P1": dict(target_pct=1.0), "P1.5": dict(target_pct=1.5),
     "P2": dict(target_pct=2.0), "TIME30": dict(target=2.0, max_bars=6), "TIME60": dict(target=2.0, max_bars=12),
     "TIME90": dict(target=2.0, max_bars=18), "TRAIL": dict(target=None, trail=1.0),
     "P1+TIME60": dict(target_pct=1.0, max_bars=12)}


def part2():
    trades = rd.collect(V)
    flags = rd.any_rule_flags(trades)
    conf = [t for t in trades if flags[id(t)]]
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    print(f"sessions {len(days)} confirmed {len(conf)}")
    for name in ["T2"] + list(V):
        rows = [(t["day"], t["res"][name][0], t["res"][name][0] * (t["entry"] - t["stop"]) / t["entry"] * 100) for t in conf]
        R = [r for _, r, _ in rows]
        P = [p for _, _, p in rows]
        h1 = [p for d, _, p in rows if d < mid]
        h2 = [p for d, _, p in rows if d >= mid]
        print(f"RESULT {name:10s} avg {mean(R):+.3f}R {mean(P):+.3f}%/trade win {100*sum(r > 0 for r in R)/len(R):4.1f}% "
              f"₪@6,667 total {66.67*sum(P):+7.0f} | halves {mean(h1):+.3f}% / {mean(h2):+.3f}%"
              f"{'  <== both halves +' if mean(h1) > 0 and mean(h2) > 0 else ''}", flush=True)


if __name__ == "__main__":
    part1()
    part2()
