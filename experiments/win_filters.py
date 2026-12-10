"""Raise the win rate of the live trade (confirmed breakout, 1R target) with ONE simple filter.
186-ish confirmed trades / ~58 sessions. For each candidate filter: kept trades, win %, avg % of position, and the
two date halves. A filter counts only if BOTH halves improve on the unfiltered trade and it keeps >= 40% of trades
(otherwise it is luck from slicing a small sample)."""
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import radar_dayon as rd  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

V = {"T1": dict(target=1.0)}


def main():
    trades = rd.collect(V)
    flags = rd.any_rule_flags(trades)
    conf = [t for t in trades if flags[id(t)]]
    spy = YahooProvider(HttpClient()).intraday("SPY", "5m", 59).bars
    by = {}
    for b in spy:
        by.setdefault(cal.to_et(b.time).date(), []).append(b)
    for t in conf:
        d = by.get(t["day"]) or []
        upto = [b for b in d if b.time <= t["t"]]
        t["spy"] = 100 * (upto[-1].close / d[0].open - 1) if upto else 0.0
        pv = v = 0.0
        for b in upto:
            pv += (b.high + b.low + b.close) / 3 * b.volume
            v += b.volume
        t["spy_vwap"] = upto[-1].close > pv / v if upto and v else True
        t["pct"] = t["res"]["T1"][0] * (t["entry"] - t["stop"]) / t["entry"] * 100
    days = sorted({t["day"] for t in conf})
    mid = days[len(days) // 2]
    base = conf

    def st(sel):
        p = [t["pct"] for t in sel]
        return (len(sel), 100 * sum(x > 0 for x in p) / len(p) if p else 0, mean(p) if p else 0)
    b_all = st(base)
    b1, b2 = st([t for t in base if t["day"] < mid]), st([t for t in base if t["day"] >= mid])
    print(f"BASE n={b_all[0]} win {b_all[1]:.1f}% avg {b_all[2]:+.3f}% | halves win {b1[1]:.1f}/{b2[1]:.1f} avg {b1[2]:+.3f}/{b2[2]:+.3f}")
    F = {
        "SPY up since open": lambda t: t["spy"] > 0,
        "SPY above its VWAP": lambda t: t["spy_vwap"],
        "SPY up >= 0.3%": lambda t: t["spy"] >= 0.3,
        "within 60 min of open": lambda t: t["mins"] <= 60,
        "after 60 min": lambda t: t["mins"] > 60,
        "rvol >= 3": lambda t: (t.get("rvol") or 0) >= 3,
        "rvol < 3": lambda t: (t.get("rvol") or 0) < 3,
        "stock up 2-6% at break": lambda t: 2 <= (t.get("up") or 0) <= 6,
        "stock up > 6%": lambda t: (t.get("up") or 0) > 6,
        "not stretched (<=2% over VWAP)": lambda t: t["feat"]["ext_vwap"] <= 2,
        "stretched (>2% over VWAP)": lambda t: t["feat"]["ext_vwap"] > 2,
        "tight base before break": lambda t: t["feat"]["tight"] <= 1.5,
        "volume dried up before break": lambda t: t["feat"]["dryup"] <= 0.8,
        "strong break volume (>=2x)": lambda t: t["feat"]["break_vol"] >= 2,
        "higher lows before break": lambda t: t["feat"]["higher_lows"] >= 0.6,
        "no gap (<2%)": lambda t: t["gap"] < 2,
        "gap >= 2%": lambda t: t["gap"] >= 2,
        "stop <= 1% away": lambda t: (t["entry"] - t["stop"]) / t["entry"] <= 0.01,
        "stop > 1% away": lambda t: (t["entry"] - t["stop"]) / t["entry"] > 0.01,
    }
    for name, f in F.items():
        sel = [t for t in base if f(t)]
        if not sel:
            continue
        a = st(sel)
        h1 = st([t for t in sel if t["day"] < mid])
        h2 = st([t for t in sel if t["day"] >= mid])
        ok = a[0] >= 0.4 * b_all[0] and h1[0] and h2[0] and h1[2] > b1[2] and h2[2] > b2[2] and h1[1] > b1[1] and h2[1] > b2[1]
        print(f"RESULT {name:32s} n={a[0]:3d} win {a[1]:4.1f}% avg {a[2]:+.3f}% | halves win {h1[1]:4.1f}/{h2[1]:4.1f} "
              f"avg {h1[2]:+.3f}/{h2[2]:+.3f}{'  <== better in both halves' if ok else ''}", flush=True)


if __name__ == "__main__":
    main()
