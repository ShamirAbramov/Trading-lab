import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from tradinglab import robot
from tradinglab.core import calendar as cal

UTC = timezone.utc


def at(h, m, day=(2026, 12, 8)):
    return cal.session(datetime(*day).date())[0].astimezone(UTC) + timedelta(hours=h, minutes=m)


def ev(sym="AAA", price=10.0, stop=9.7, target=10.6):
    return dict(symbol=sym, price=price, stop=stop, target=target, grade="A")


class RobotTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()

    def test_enter_target_and_ils_pnl(self):
        b = robot.Robot(self.home)
        r = b.enter(ev(), 3.5, at(0, 30))
        self.assertTrue(r["ok"])
        n = r["order"]["shares"]
        self.assertLessEqual(n * 10.02 * 3.5, robot.START_ILS)
        self.assertEqual(b.manage({"AAA": 10.3}, at(0, 40)), [])           # between stop and target: hold
        t = b.manage({"AAA": 10.65}, at(1, 0))[0]
        self.assertEqual(t["outcome"], "target")
        self.assertGreater(t["pnl_ils"], 0)
        self.assertEqual(b.s["positions"], {})
        self.assertAlmostEqual(b.s["cash_ils"], robot.START_ILS + t["pnl_ils"], places=1)

    def test_stop_daily_loss_halt_and_limits(self):
        b = robot.Robot(self.home)
        for i, sym in enumerate(["A1", "A2", "A3"]):
            self.assertTrue(b.enter(ev(sym), 3.5, at(0, 30 + i))["ok"] or i > 0)
            b.manage({sym: 9.0}, at(0, 31 + i))                            # stop
        self.assertTrue(b.today(at(1, 0))["halted"])                       # lost > 1,000 ILS: no more today
        self.assertFalse(b.enter(ev("A4"), 3.5, at(1, 0))["ok"])
        b2 = robot.Robot(tempfile.mkdtemp())
        b2.enter(ev("Z"), 3.5, at(0, 30))
        self.assertIn("כבר", b2.enter(ev("Z"), 3.5, at(0, 31))["reason"])

    def test_close_before_end_and_kill_switch(self):
        ks = os.path.join(self.home, "KILL")
        b = robot.Robot(self.home, ks)
        b.enter(ev(), 3.5, at(0, 30))
        sess = cal.session(datetime(2026, 12, 8).date())
        t = b.manage({"AAA": 10.2}, (sess[1] - timedelta(minutes=3)).astimezone(UTC))[0]
        self.assertEqual(t["outcome"], "time")
        open(ks, "w").close()
        self.assertFalse(b.enter(ev("BBB"), 3.5, at(1, 0))["ok"])

    def test_stale_position_closed_next_day_and_persisted(self):
        b = robot.Robot(self.home)
        b.enter(ev(), 3.5, at(0, 30))
        b.save(at(0, 30))
        b = robot.Robot(self.home)
        t = b.manage({}, at(0, 5, day=(2026, 12, 9)))[0]
        self.assertEqual(t["outcome"], "time")


    def test_size_compounds_with_equity(self):
        b = robot.Robot(self.home)
        n0 = b.enter(ev("A1", price=100, stop=90, target=120), 3.5, at(0, 30))["order"]["shares"]
        b.manage({"A1": 121}, at(0, 40))                                    # a winner: equity up
        n1 = b.enter(ev("A2", price=100, stop=90, target=120), 3.5, at(0, 50))["order"]["shares"]
        self.assertGreater(n1, n0)


    def test_three_positions_fit_and_no_crumbs(self):
        b = robot.Robot(self.home)
        ok = [b.enter(ev(f"S{i}", price=50, stop=49.5, target=51), 3.5, at(0, 30 + i))["ok"] for i in range(4)]
        self.assertEqual(ok, [True, True, True, False])                    # tight stops: each capped at 1/3
        self.assertTrue(all(p["shares"] * 50 * 3.5 <= robot.START_ILS / 3 + 1 for p in b.s["positions"].values()))


if __name__ == "__main__":
    unittest.main()
