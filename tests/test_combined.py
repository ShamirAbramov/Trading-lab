import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import combined
from test_momentum import series


class CombinedTest(unittest.TestCase):
    def daily(self):
        d = {f"M{i}": series(0.002 + i * 0.0002, wiggle=0.02) for i in range(25)}        # trending, volatile
        d.update({f"L{i}": series(0.0003, wiggle=0.004 + i * 0.0002) for i in range(35)})  # calm
        d["SPY"] = series(0.0005, start=400)
        return d

    def test_targets_half_and_half(self):
        d = self.daily()
        tg = combined.targets(d, [s for s in d if s.startswith("L") or s.startswith("M")])
        self.assertAlmostEqual(sum(t["weight"] for t in tg.values()), 1.0, places=6)
        mom = sum(t["weight"] for s, t in tg.items() if "מומנטום" in t["sleeve"] and "+" not in t["sleeve"])
        self.assertGreater(mom, 0.3)
        self.assertTrue(any(t["sleeve"] == "רגועה" for t in tg.values()))

    def test_update_rebalances_monthly_and_marks(self):
        home = tempfile.mkdtemp()
        d = self.daily()
        members = list(d)
        a = combined.update(home, d, members, datetime(2026, 12, 7, 21, tzinfo=timezone.utc))
        self.assertEqual(len(a["rebalances"]), 1)
        self.assertAlmostEqual(a["equity"], 20000 * (1 - combined.COST), places=0)
        b = combined.update(home, d, members, datetime(2026, 12, 8, 21, tzinfo=timezone.utc))
        self.assertEqual(len(b["rebalances"]), 1)                     # same month: no new rebalance
        c = combined.update(home, d, members, datetime(2027, 1, 4, 21, tzinfo=timezone.utc))
        self.assertEqual(len(c["rebalances"]), 2)
        self.assertIn("רגועה", c["sleeves"])


if __name__ == "__main__":
    unittest.main()
