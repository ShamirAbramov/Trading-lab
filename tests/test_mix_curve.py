"""Site chart for the combined paper book (owner 30.12 "תתקדם את הגרפים"): a forward-only daily value curve."""
import unittest

from tradinglab import mix_paper as MX


class MixCurveTest(unittest.TestCase):
    def book(self):
        b = MX.empty_book()
        b["rebalances"] = [dict(day="2026-12-28", why="x", equity_ils=19538.4)]
        return b

    def test_seed_start_and_recorded_rebalance_then_today(self):
        b = self.book()
        MX.mark_curve(b, "2026-12-30")
        days = [p["day"] for p in b["curve"]]
        self.assertEqual(days, ["2026-12-23", "2026-12-28", "2026-12-30"])
        self.assertEqual(b["curve"][0]["equity"], 20000.0)
        self.assertEqual(b["curve"][1]["equity"], 19538.4)
        self.assertAlmostEqual(b["curve"][2]["equity"], MX.equity(b), places=2)

    def test_same_day_replaces_and_never_writes_back(self):
        b = self.book()
        MX.mark_curve(b, "2026-12-30")
        b["crypto_ils"] -= 100
        MX.mark_curve(b, "2026-12-30")
        self.assertEqual(len(b["curve"]), 3)
        self.assertAlmostEqual(b["curve"][-1]["equity"], MX.equity(b), places=2)
        MX.mark_curve(b, "2026-12-29")            # an earlier day is ignored
        self.assertEqual([p["day"] for p in b["curve"]][-1], "2026-12-30")

    def test_marking_changes_no_sleeve(self):
        b = self.book()
        before = (b["crypto_ils"], b["ny_ils"], b["units"], b["deposited"])
        MX.mark_curve(b, "2026-12-30")
        self.assertEqual(before, (b["crypto_ils"], b["ny_ils"], b["units"], b["deposited"]))

    def test_summary_carries_curve(self):
        b = self.book()
        MX.mark_curve(b, "2026-12-30")
        s = MX.summary(b)
        self.assertEqual(len(s["curve"]), 3)
        self.assertIn("invvol_done", s)

    def test_first_month_counts_from_start(self):
        b = self.book()
        b["months"] = {"2026-12": dict(nav_start=0.98, nav_end=0.96)}
        self.assertEqual(MX.summary(b)["months_pct"]["2026-12"], -4.0)


if __name__ == "__main__":
    unittest.main()
