import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import manager
from tradinglab.core.io import write_json


class ManagerTest(unittest.TestCase):
    def setUp(self):
        import tradinglab.robot as rmod
        self._us, rmod.US_TRADING = rmod.US_TRADING, True

    def tearDown(self):
        import tradinglab.robot as rmod
        rmod.US_TRADING = self._us

    def test_grades(self):
        self.assertEqual(manager.grade("robot", [0.5] * 5)["multiplier"], 1.0)          # too few: normal size
        up = manager.grade("robot", [1.0, 0.8, -0.2, 0.9, 0.7, 1.1, -0.1, 0.6, 0.9, 1.0, 0.8, 0.5])
        self.assertGreater(up["multiplier"], 1.0)
        down = manager.grade("robot", [-0.3, 0.1, -0.5, 0.2, -0.4, 0.0, -0.2, 0.1, -0.3, -0.1])
        self.assertLess(down["multiplier"], 1.0)
        bad = manager.grade("tase", [-1.0 + 0.01 * i for i in range(40)])
        self.assertTrue(bad["paused"])
        self.assertEqual(bad["multiplier"], 0)

    def test_decide_reads_engines_and_robot_respects_pause(self):
        home = tempfile.mkdtemp()
        write_json(f"{home}/robot.json", dict(trades=[dict(R=-1.0 + 0.001 * i, symbol="X", day="2026-12-01") for i in range(40)], positions={}, orders=[],
                                              days={}, cash_ils=20000, start_ils=20000, start=None))
        d = manager.decide(home, datetime(2026, 12, 8, 22, tzinfo=timezone.utc))
        self.assertTrue(d["engines"]["robot"]["paused"])
        from tradinglab.robot import Robot
        r = Robot(home).enter(dict(symbol="AAA", price=10, stop=9.7, target=10.6), 3.5,
                              datetime(2026, 12, 9, 17, tzinfo=timezone.utc))
        self.assertFalse(r["ok"])
        self.assertIn("המנהל", r["reason"])


if __name__ == "__main__":
    unittest.main()
