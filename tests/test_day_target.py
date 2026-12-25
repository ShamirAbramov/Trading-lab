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


class TargetLadderTest(unittest.TestCase):
    """owner 20.12 "כל כמה ימים מוצלחים היעד עולה"."""

    def _bot(self, home, days):
        bot = R.Robot(home)
        for k, pnl in days:
            bot.s["days"][k] = dict(entries=0, pnl_ils=pnl, halted=None)
        return bot

    def setUp(self):
        self._old = R.TARGET_LADDER_SINCE
        R.TARGET_LADDER_SINCE = "2026-12-21"

    def tearDown(self):
        R.TARGET_LADDER_SINCE = self._old

    def test_owner_numbers(self):
        self.assertEqual((R.TARGET_STREAK, R.TARGET_STEP_ILS, R.TARGET_CAP_ILS), (3, 50.0, 400.0))
        self.assertEqual(R.TARGET_LADDER_SINCE, "2026-12-21")

    def test_off_before_start(self):
        R.TARGET_LADDER_SINCE = "2099-01-01"
        with tempfile.TemporaryDirectory() as home:
            bot = self._bot(home, [("2026-12-21", 300), ("2026-12-22", 300), ("2026-12-23", 300)])
            self.assertEqual(bot.day_target("2026-12-24"), 200.0)

    def test_rises_after_streak_and_caps(self):
        with tempfile.TemporaryDirectory() as home:
            days = [("2026-12-%02d" % d, 500) for d in range(21, 21 + 15)]
            bot = self._bot(home, days)
            self.assertEqual(bot.day_target("2026-12-21"), 200.0)
            self.assertEqual(bot.day_target("2026-12-24"), 250.0)   # after 3 days at target
            self.assertEqual(bot.day_target("2026-12-27"), 300.0)
            self.assertEqual(bot.day_target("2027-01-05"), 400.0)   # cap

    def test_day_judged_against_its_own_target(self):
        with tempfile.TemporaryDirectory() as home:
            # 3 days of ₪220 -> ₪250; then ₪220 days no longer count, so it stays
            bot = self._bot(home, [("2026-12-%02d" % d, 220) for d in range(21, 27)])
            self.assertEqual(bot.day_target("2026-12-27"), 250.0)

    def test_losing_day_steps_down(self):
        with tempfile.TemporaryDirectory() as home:
            bot = self._bot(home, [("2026-12-21", 300), ("2026-12-22", 300), ("2026-12-23", 300), ("2026-12-24", -40)])
            self.assertEqual(bot.day_target("2026-12-24"), 250.0)
            self.assertEqual(bot.day_target("2026-12-25"), 200.0)
            bot.s["days"]["2026-12-25"] = dict(entries=0, pnl_ils=-10, halted=None)
            self.assertEqual(bot.day_target("2026-12-26"), 200.0)   # never below the start

    def test_drawdown_resets(self):
        with tempfile.TemporaryDirectory() as home:
            bot = self._bot(home, [("2026-12-%02d" % d, 300) for d in range(21, 24)])
            self.assertEqual(bot.day_target("2026-12-24"), 250.0)
            bot.s["guard"] = dict(peak_ils=bot.equity({}, 3.6) / 0.94)
            self.assertEqual(bot.day_target("2026-12-24"), 200.0)

    def test_sizes_do_not_change(self):
        # the ladder moves only the stop point: the trade sizes are the same with any target
        a = trade([("10:05", 1.0), ("10:10", 2.0)])
        b = trade([("10:05", 1.0), ("10:10", 2.0)])
        tase._day_stop({"A": a}, 20000, target=200 / 20000)
        tase._day_stop({"B": b}, 20000, target=400 / 20000)
        self.assertEqual(a["size_ils"], b["size_ils"])
