import os
import tempfile
import unittest
from datetime import date

from tradinglab import ai_paper as AP


class AiPaperTest(unittest.TestCase):
    def test_frozen_model_loads_and_passes_its_self_test(self):
        m = AP.TreeModel.load()
        self.assertEqual(len(m.features), 11)
        self.assertEqual(len(m.selftest), 200)
        p = m.proba([0.5] * 11)
        self.assertTrue(0 < p < 1)

    def test_anchor_weeks(self):
        self.assertEqual(AP.anchor_week_of(date(2026, 12, 18)), date(2026, 12, 18))
        self.assertEqual(AP.anchor_week_of(date(2026, 12, 16)), date(2026, 12, 18))
        self.assertIsNone(AP.anchor_week_of(date(2026, 12, 25)))
        self.assertEqual(AP.anchor_week_of(date(2027, 1, 15)), date(2027, 1, 15))
        self.assertIsNone(AP.anchor_week_of(date(2026, 11, 20)))            # before the start

    def test_v3_exits(self):
        self.assertEqual(AP.run_trade(100, [("d1", 95), ("d2", 92.9)])[2], "stop")       # -7.1%
        self.assertEqual(AP.run_trade(100, [("d1", 130), ("d2", 110)])[2], "trail")      # 15% under the 130 peak
        days = [(f"d{i}", 101.0) for i in range(1, 61)]
        self.assertEqual(AP.run_trade(100, days)[:3], ("d60", 101.0, "time"))
        self.assertEqual(AP.run_trade(100, days[:10])[2], "open")

    def test_book_entry_next_close_and_spy_same_days(self):
        book = AP.empty_book()
        AP.add_cohort(book, "2026-12-18", [("AAA", 0.7), ("BBB", 0.6)], {"name": "m"})
        self.assertFalse(AP.add_cohort(book, "2026-12-18", [("AAA", 0.7)], {"name": "m"}))   # once per signal
        spy = [("2026-12-18", 600.0), ("2026-12-21", 606.0), ("2026-12-22", 612.0)]
        bars = {"AAA": [("2026-12-18", 50.0), ("2026-12-21", 10.0), ("2026-12-22", 9.0)],
                "BBB": [("2026-12-21", 20.0), ("2026-12-22", 21.0)]}
        AP.update(book, bars, spy)
        a, b = book["cohorts"][0]["trades"]
        self.assertEqual(a["entry_px"], 10.0)                               # the next day's close, not the signal day's
        self.assertEqual(a["reason"], "stop")
        self.assertAlmostEqual(a["ret"], 9 / 10 - 1 - 0.005, places=6)
        self.assertAlmostEqual(a["spy_ret"], 612 / 606 - 1, places=5)
        self.assertEqual(b["status"], "open")
        s = AP.summary(book)
        self.assertEqual((s["closed_trades"], s["open_trades"]), (1, 1))
        d = tempfile.mkdtemp()
        AP.save_book(book, os.path.join(d, "b.json"))
        self.assertEqual(AP.load_book(os.path.join(d, "b.json"))["cohorts"][0]["signal_day"], "2026-12-18")
        self.assertIn("ספר נייר", AP.report_md(book))

    def test_stock_that_stops_trading_is_sold_at_its_last_close(self):
        book = AP.empty_book()
        AP.add_cohort(book, "2026-12-18", [("DEAD", 0.9)], {"name": "m"})
        spy = [(f"2026-12-{d:02d}", 600.0) for d in (18, 21, 22, 23, 24, 28, 29, 30, 31)]
        AP.update(book, {"DEAD": [("2026-12-21", 10.0), ("2026-12-22", 9.8)]}, spy)
        t = book["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["reason"], t["exit_day"]), ("closed", "stopped_trading", "2026-12-22"))


if __name__ == "__main__":
    unittest.main()
