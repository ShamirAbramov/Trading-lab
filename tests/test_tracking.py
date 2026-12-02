import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import tracking
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar

UTC = timezone.utc


class S:
    def __init__(self, bars):
        self.bars = bars


def daily(closes, start=date(2026, 6, 1)):
    out, d = [], start
    for c in closes:
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        t = cal.session(d)[0]
        out.append(Bar(t, c, c * 1.01, c * 0.99, c, 1e6))
        d += timedelta(days=1)
    return out


def opp(sym, t, stop, target, strat="donchian"):
    return dict(symbol=sym, strategy=strat, strategy_he="x", signal_time=t.isoformat(), ref_price=100,
                stop=stop, target=target, proven=True, evidence_grade="positive", score=80)


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()

    def test_record_dedup_and_entry_next_open(self):
        bars = daily([100] * 5)
        now = datetime(2026, 6, 10, tzinfo=UTC)
        o = opp("AAA", bars[1].time, 90, 120)
        self.assertEqual(tracking.record(self.home, "swing", [o], now), 1)
        self.assertEqual(tracking.record(self.home, "swing", [o], now), 0)   # same signal twice → one record
        tracking.update(self.home, "swing", {"AAA": S(bars)}, now)
        r = tracking.load(self.home, "swing")[0]
        self.assertEqual(r["entry_time"], bars[2].time.isoformat())          # next bar, never the signal bar
        self.assertEqual(r["status"], "open")

    def test_target_and_stop_first(self):
        bars = daily([100, 100, 100, 104, 130])
        now = datetime(2026, 6, 20, tzinfo=UTC)
        tracking.record(self.home, "swing", [opp("AAA", bars[0].time, 90, 120)], now)
        s = tracking.update(self.home, "swing", {"AAA": S(bars)}, now)
        r = tracking.load(self.home, "swing")[0]
        self.assertEqual((r["status"], r["outcome"]), ("closed", "target"))
        self.assertEqual(s["strategies"][0]["win_rate_pct"], 100.0)
        # a bar touching both stop and target counts as a stop (conservative)
        b = daily([100, 100])
        b.append(Bar(b[-1].time + timedelta(days=1), 100, 125, 85, 100, 1e6))
        tracking.record(self.home, "swing", [opp("BBB", b[0].time, 90, 120)], now)
        tracking.update(self.home, "swing", {"BBB": S(b)}, now)
        r = [x for x in tracking.load(self.home, "swing") if x["symbol"] == "BBB"][0]
        self.assertEqual(r["outcome"], "stop")
        self.assertLess(r["ret_final"], 0)

    def test_time_exit_after_horizon(self):
        bars = daily([100] * 25)
        now = datetime(2026, 7, 30, tzinfo=UTC)
        tracking.record(self.home, "swing", [opp("AAA", bars[0].time, 50, 200)], now)
        tracking.update(self.home, "swing", {"AAA": S(bars)}, now)
        r = tracking.load(self.home, "swing")[0]
        self.assertEqual((r["status"], r["outcome"]), ("closed", "time"))
        self.assertIn("ret_20", r)

    def test_breadth(self):
        up = {f"U{i}": S(daily([100 + j for j in range(210)])) for i in range(150)}
        dn = {f"D{i}": S(daily([300 - j for j in range(210)])) for i in range(60)}
        br = tracking.breadth({**up, **dn}, lambda s: "tech" if s[0] == "U" else "energy", min_symbols=100)
        self.assertEqual(br["n"], 210)
        self.assertEqual(br["advancers"], 150)
        self.assertEqual(br["above50_pct"], round(100 * 150 / 210))
        self.assertEqual(br["sectors"][0]["sector"], "tech")
        self.assertIsNone(tracking.breadth(up, lambda s: "tech", min_symbols=200))

    def test_live_disable_switches_off_failing_strategy(self):
        from tradinglab.config import Workspace
        ws = Workspace(self.home)
        now = datetime(2026, 8, 30, tzinfo=UTC)
        bars = daily([100, 100] + [100] * 3)
        bars[2] = Bar(bars[2].time, 100, 100.5, 80, 85, 1e6)          # every signal hits its stop next day
        opps = [dict(opp(f"S{i}", bars[0].time, 90, 130, strat="rsi2")) for i in range(16)]
        tracking.record(self.home, "swing", opps, now)
        tracking.update(self.home, "swing", {f"S{i}": S(bars) for i in range(16)}, now)
        self.assertEqual(ws.live_disabled("swing"), ["rsi2"])
        self.assertNotIn("rsi2", ws.strategies("swing"))


if __name__ == "__main__":
    unittest.main()
