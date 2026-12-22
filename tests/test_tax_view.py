import unittest
from datetime import datetime, timezone

from tradinglab.robot import tax_view

NOW = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)


class TaxViewTest(unittest.TestCase):
    def test_split_and_tax(self):
        trades = [dict(day="2026-12-22", pnl_ils=400.0), dict(day="2026-12-23", pnl_ils=-100.0),
                  dict(day="2025-12-30", pnl_ils=1000.0)]
        pos = {"FLO": dict(shares=100, entry=5.0, last=5.5, fx=3.3)}
        v = tax_view(trades, pos, {"FLO": 6.0}, 3.5, NOW)
        self.assertAlmostEqual(v["trading_pnl_ils"], 1300 + 100 * 1.0 * 3.3, places=2)   # price move at the entry rate
        self.assertAlmostEqual(v["fx_pnl_ils"], 100 * 6.0 * 0.2, places=2)               # the dollar's move only
        self.assertAlmostEqual(v["tax_year_ils"], 0.25 * 300, places=2)                   # this year's net only
        self.assertAlmostEqual(v["after_tax_pnl_ils"], v["trading_pnl_ils"] + v["fx_pnl_ils"] - 75, places=2)

    def test_no_tax_on_a_losing_year(self):
        v = tax_view([dict(day="2026-01-05", pnl_ils=-50.0)], {}, {}, 3.4, NOW)
        self.assertEqual(v["tax_year_ils"], 0.0)


if __name__ == "__main__":
    unittest.main()
