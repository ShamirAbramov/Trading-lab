import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import surge, tracking
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar


def daily(rows, start=date(2026, 9, 1)):
    out, d = [], start
    for c, v in rows:
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        out.append(Bar(cal.session(d)[0], c, c * 1.02, c * 0.98, c, v))
        d += timedelta(days=1)
    return out


class SurgeTest(unittest.TestCase):
    def test_dogz_like_early_surge(self):
        hist = daily([(0.25, 40000)] * 40)                      # ~$10K/day for weeks
        s = surge.evaluate("DOGZ", hist, 0.35, 32e6, 54.0, today_low=0.24)
        self.assertEqual(s["stage"], "early")
        self.assertGreater(s["ratio"], 1000)
        s["has_news"] = False
        self.assertIn("בלי חדשות שמסבירות", surge.risk_notes(s))
        self.assertIn("מתחת לדולר", surge.alert_text(s))

    def test_late_stage_after_prior_surge(self):
        hist = daily([(0.25, 40000)] * 40 + [(0.35, 9e7)])
        s = surge.evaluate("DOGZ", hist, 0.54, 24e6, 54.0)
        self.assertEqual(s["stage"], "late")

    def test_ordinary_day_is_not_a_surge(self):
        hist = daily([(50, 2e6)] * 40)
        self.assertIsNone(surge.evaluate("AAA", hist, 51, 1.2e8, 2.0))         # 1.2x volume, +2%
        self.assertIsNone(surge.evaluate("AAA", hist[:5], 80, 9e9, 60.0))      # too little history

    def test_track_surge_outcome_next_open(self):
        import tempfile
        home = tempfile.mkdtemp()
        bars = daily([(1.0, 1e6)] * 3 + [(1.3, 1e6), (0.9, 1e6)])
        s = dict(symbol="ZZZ", stage="early", price=1.0, low=0.95)
        opp = surge.as_opportunity(s, bars[0].time.isoformat())
        tracking.record(home, "surge", [opp], datetime(2026, 10, 1, tzinfo=timezone.utc))
        tracking.update(home, "surge", {"ZZZ": type("S", (), {"bars": bars})()}, datetime(2026, 10, 1, tzinfo=timezone.utc))
        r = tracking.load(home, "surge")[0]
        self.assertEqual(r["entry_time"], bars[1].time.isoformat())
        self.assertEqual(r["outcome"], "stop")


if __name__ == "__main__":
    unittest.main()
