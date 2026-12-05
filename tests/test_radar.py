import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import radar, tracking
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar

D = date(2026, 12, 3)


def bars(n, start=100.0, step=0.1, vol=50000):
    o = cal.session(D)[0]
    out, p = [], start
    for i in range(n):
        out.append(Bar(o + timedelta(minutes=5 * i), p, p + 0.3, p - 0.2, p + step, vol))
        p += step
    return out


class RadarTest(unittest.TestCase):
    def setUp(self):
        self.lv = radar.arm_levels(bars(12), prev_close=98.0, avg_daily_volume=2e6)

    def test_arm(self):
        self.assertAlmostEqual(self.lv["hod"], max(b.high for b in bars(12)), places=6)
        self.assertIsNotNone(self.lv["vwap"])
        self.assertIsNone(radar.arm_levels(bars(2), 98, 1e6))

    def test_breakout_detected_with_volume(self):
        q = dict(price=self.lv["hod"] * 1.004, day_volume=1.5e6)          # 60 min in: expected ~0.255*2M
        e = radar.check("AAA", self.lv, q, 60)
        self.assertIsNotNone(e)
        self.assertGreater(e["rvol"], 1.5)
        self.assertLess(e["stop"], e["price"])
        self.assertAlmostEqual(e["target"] - e["price"], 2 * (e["price"] - e["stop"]), places=3)
        self.assertLessEqual(e["risk_pct"], 3.0)
        self.assertIn("שיא יומי חדש", radar.alert_text(e))

    def test_no_breakout_cases(self):
        hod = self.lv["hod"]
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 0.999, day_volume=3e6), 60))   # not above HOD
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 1.004, day_volume=2e5), 60))   # thin volume
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 1.004, day_volume=3e6), 10))   # too early
        flat = dict(self.lv, prev_close=hod)                                                          # not up 2%
        self.assertIsNone(radar.check("AAA", flat, dict(price=hod * 1.004, day_volume=3e6), 60))

    def test_tracked_same_day(self):
        home = tempfile.mkdtemp()
        b = bars(30)
        e = radar.check("AAA", self.lv, dict(price=self.lv["hod"] * 1.004, day_volume=1.5e6), 60)
        t = b[11].time + timedelta(minutes=3)
        tracking.record(home, "radar", [radar.as_opportunity(e, t.isoformat())], datetime(2026, 12, 3, 18, tzinfo=timezone.utc))
        tracking.update(home, "radar", {"AAA": type("S", (), {"bars": b})()}, datetime(2026, 12, 3, 18, tzinfo=timezone.utc))
        r = tracking.load(home, "radar")[0]
        self.assertEqual(r["entry_time"], b[12].time.isoformat())
        self.assertIn(r["status"], ("open", "closed"))

    def test_volume_curve(self):
        self.assertAlmostEqual(radar.expected_volume_fraction(0), 0.12)
        self.assertEqual(radar.expected_volume_fraction(400), 1.0)


if __name__ == "__main__":
    unittest.main()
