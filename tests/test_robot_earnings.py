import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import robot

NOW = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc)      # Wednesday, New York open


def ev(sym):
    return dict(symbol=sym, price=50.0, stop=49.0, target=52.0, grade="A")


class RobotEarningsTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.home, "market"))
        with open(os.path.join(self.home, "market", "context.json"), "w") as f:
            json.dump(dict(earnings={"TOD": dict(date="2026-12-23"), "TOM": dict(date="2026-12-24"),
                                     "LATER": dict(date="2026-12-30")}), f)
        self.old = robot.US_TRADING
        robot.US_TRADING = True

    def tearDown(self):
        robot.US_TRADING = self.old

    def test_blocks_today_and_next_session_only(self):
        b = robot.Robot(self.home)
        self.assertIn("דוח", b.enter(ev("TOD"), 3.3, NOW)["reason"])
        self.assertIn("דוח", b.enter(ev("TOM"), 3.3, NOW)["reason"])
        self.assertTrue(b.enter(ev("LATER"), 3.3, NOW)["ok"])

    def test_no_calendar_no_block(self):
        b = robot.Robot(tempfile.mkdtemp())
        self.assertTrue(b.enter(ev("TOD"), 3.3, NOW)["ok"])


if __name__ == "__main__":
    unittest.main()
