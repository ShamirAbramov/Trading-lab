import os
import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import robot as rmod

UTC = timezone.utc
NOW = datetime(2026, 12, 21, 16, 0, tzinfo=UTC)          # Monday


def ta(pnl, size=3000.0, sym="TEVA"):
    return dict(symbol=sym, side="קנייה", open=10.0, close=10.0 + pnl / 300, size_ils=size, pnl_ils=pnl)


class MoneyGuardTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.kill = os.path.join(self.home, "KILL_SWITCH")
        self.b = rmod.Robot(self.home, self.kill)

    def test_kill_switch_blocks_tel_aviv_reserve(self):
        open(self.kill, "w").write("x")
        self.assertEqual(self.b.reserve_tase("2026-12-21", now=NOW), 0.0)
        self.assertIn("מתג חירום", self.b.s["tase_reserved"]["blocked"])

    def test_tel_aviv_loss_trips_daily_stop(self):
        self.b.book_tase("2026-12-21", [ta(-1100.0)], NOW)
        trips = self.b.check_guards("2026-12-21", NOW)
        self.assertTrue(any("הפסד יומי" in t for t in trips))
        self.assertIsNotNone(self.b.guard(NOW, "2026-12-21"))

    def test_weekly_loss_blocks_until_next_week(self):
        self.b.book_tase("2026-12-21", [ta(-350.0)], NOW)
        self.assertEqual(self.b.check_guards("2026-12-21", NOW), [])
        self.b.book_tase("2026-12-22", [ta(-300.0)], NOW)
        trips = self.b.check_guards("2026-12-22", NOW)
        self.assertEqual(len([t for t in trips if "שבועי" in t]), 1)
        self.assertEqual(self.b.check_guards("2026-12-22", NOW), [])          # one alert per trip, not per run
        self.assertEqual(self.b.reserve_tase("2026-12-23", now=NOW), 0.0)
        self.assertIsNone(self.b.guard(NOW, "2026-12-28"))                     # next ISO week: free again

    def test_drawdown_locks_until_resume(self):
        self.b.s["cash_ils"] = 21000.0
        self.b.check_guards("2026-12-21", NOW)                                   # new peak 21,000
        self.b.s["days"]["2026-12-14"] = dict(entries=0, pnl_ils=0.0, halted=None)
        self.b.s["cash_ils"] = 21000.0 * 0.89                                   # -11% from the peak
        trips = self.b.check_guards("2026-12-29", NOW)
        self.assertTrue(any("מהשיא" in t for t in trips))
        self.assertIn("עד אישור", self.b.guard(NOW, "2027-01-05"))
        self.b.resume(NOW)
        self.assertIsNone(self.b.guard(NOW, "2027-01-05"))
        self.assertAlmostEqual(self.b.s["guard"]["peak_ils"], 21000.0 * 0.89, places=2)

    def test_no_trip_on_todays_account(self):
        """The account as it stood on 18.12 (₪19,512, week -₪327) must not trip anything when this ships."""
        self.b.s["cash_ils"] = 19511.67
        for k, v in {"2026-12-14": -448.61, "2026-12-15": 99.28, "2026-12-16": -78.3, "2026-12-17": 78.09,
                     "2026-12-18": 22.85}.items():
            self.b.s["days"][k] = dict(entries=0, pnl_ils=v, halted=None)
        self.assertEqual(self.b.check_guards("2026-12-18", NOW), [])
        self.assertIsNone(self.b.guard(NOW, "2026-12-21"))
        self.assertGreater(self.b.reserve_tase("2026-12-21", now=NOW), 0)



class StaleDataGuardTest(unittest.TestCase):
    def test_fresh_us_close(self):
        from datetime import date
        from tradinglab import tase
        morning_16 = datetime(2026, 12, 16, 7, 15, tzinfo=UTC)               # Tel Aviv morning, before New York opens
        self.assertEqual(tase.last_us_session(morning_16), date(2026, 12, 15))
        self.assertFalse(tase.fresh_us_close(date(2026, 12, 14), morning_16))   # what really happened on 16.12
        self.assertTrue(tase.fresh_us_close(date(2026, 12, 15), morning_16))
        monday = datetime(2026, 12, 21, 7, 15, tzinfo=UTC)
        self.assertTrue(tase.fresh_us_close(date(2026, 12, 18), monday))       # Friday's close is fresh on Monday
        stored = {"2026-12-09": "2026-12-08", "2026-12-10": "2026-12-09", "2026-12-11": "2026-12-10",
                  "2026-12-14": "2026-12-11", "2026-12-15": "2026-12-14", "2026-12-17": "2026-12-16",
                  "2026-12-18": "2026-12-17"}                                 # the real plans that were fine
        for day, us in stored.items():
            self.assertTrue(tase.fresh_us_close(date.fromisoformat(us), datetime.fromisoformat(day + "T07:15:00+00:00")))


if __name__ == "__main__":
    unittest.main()
