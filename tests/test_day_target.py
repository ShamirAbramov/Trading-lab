import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import robot as R
from tradinglab import tase


def trade(path, exited=None, ret=None, size=5000):
    t = dict(size_ils=size, _path=path, exited_at=exited, ret_pct=ret if ret is not None else path[-1][1], exit_reason=None)
    return t


class DayStopTargetTest(unittest.TestCase):
    def test_target_closes_open_trades(self):
        # two trades of ₪5,000: +2% and +2.5% at 10:10 -> ₪225 > 1% of ₪20,000 (₪200)
        a = trade([("10:05", 1.0), ("10:10", 2.0), ("10:15", 0.5)])
        b = trade([("10:05", 1.0), ("10:10", 2.5), ("10:15", -1.0)])
        tm = tase._day_stop({"A": a, "B": b}, 20000, target=0.01)
        self.assertEqual(tm, "10:10")
        self.assertEqual((a["exit_reason"], a["ret_pct"]), ("day_target", 2.0))
        self.assertEqual((b["exit_reason"], b["ret_pct"]), ("day_target", 2.5))

    def test_no_target_keeps_old_behaviour(self):
        a = trade([("10:05", 1.0), ("10:10", 2.0), ("10:15", 0.5)])
        self.assertIsNone(tase._day_stop({"A": a}, 20000))
        self.assertIsNone(a["exit_reason"])

    def test_loss_stop_still_first(self):
        a = trade([("10:05", -5.0), ("10:10", 9.0)], size=10000)
        self.assertEqual(tase._day_stop({"A": a}, 20000, target=0.01), "10:05")
        self.assertEqual(a["exit_reason"], "day_stop")

    def test_target_constants(self):
        self.assertEqual(tase.DAY_TARGET_ILS, 200.0)
        self.assertEqual(R.DAY_TARGET_ILS, 200.0)
        self.assertEqual(tase.TARGET_SINCE, R.DAY_TARGET_SINCE)


class RobotTargetGuardTest(unittest.TestCase):
    def test_guard_after_target(self):
        with tempfile.TemporaryDirectory() as home:
            bot = R.Robot(home)
            now = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
            day = "2026-12-21"
            bot.s["days"][day] = dict(entries=0, pnl_ils=250.0, halted=None)
            self.assertIn("יעד היומי", bot.guard(now, day))
            trips = bot.check_guards(day, now)
            self.assertTrue(any("יעד היומי" in x for x in trips))
            self.assertEqual(bot.check_guards(day, now), [])          # one alert only

    def test_no_guard_before_start_or_below(self):
        with tempfile.TemporaryDirectory() as home:
            bot = R.Robot(home)
            now = datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc)
            bot.s["days"]["2026-12-18"] = dict(entries=0, pnl_ils=500.0, halted=None)
            self.assertIsNone(bot.guard(now, "2026-12-18"))
            bot.s["days"]["2026-12-21"] = dict(entries=0, pnl_ils=150.0, halted=None)
            self.assertIsNone(bot.guard(now, "2026-12-21"))


if __name__ == "__main__":
    unittest.main()
