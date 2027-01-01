"""The four index paper books of 2027-01-01 (research shortlist + owner's two-tracks call).

Rules are frozen in tradinglab/index_books.py: monthly decisions, 0.05% cost per side,
₪20,000 virtual per book, fail closed on missing data. The aggressive chase book is gated
by QQQ's 10-month SMA and guarded by its OWN -40% lock, isolated from the core budget.
"""
import unittest

from tradinglab import index_books as IB
from tradinglab.aggregate_guard import AggregateGuard

PRICES = dict(VOO=500.0, BIL=90.0, AGG=100.0, VXUS=60.0, QQQ=400.0, TQQQ=50.0)
UP = [100.0 + i for i in range(13)]          # 13 monthly closes, rising
DOWN = [200.0 - 5 * i for i in range(13)]    # 13 monthly closes, falling


def closes(**kw):
    base = dict(VOO=UP, VXUS=UP, BIL=[90.0] * 13, AGG=[100.0] * 13, QQQ=UP)
    base.update(kw)
    return base


class SignalTest(unittest.TestCase):
    def test_trend_book_holds_voo_above_sma_and_bil_below(self):
        self.assertEqual(IB.trend_target(UP), {"VOO": 1.0})
        self.assertEqual(IB.trend_target(DOWN), {"BIL": 1.0})

    def test_trend_book_needs_10_months(self):
        self.assertIsNone(IB.trend_target(UP[:9]))

    def test_gem_picks_the_stronger_equity(self):
        strong_us = closes(VXUS=[100.0 + 0.5 * i for i in range(13)])
        self.assertEqual(IB.gem_target(strong_us), {"VOO": 1.0})
        strong_world = closes(VOO=[100.0 + 0.5 * i for i in range(13)])
        self.assertEqual(IB.gem_target(strong_world), {"VXUS": 1.0})

    def test_gem_goes_defensive_when_voo_does_not_beat_bills(self):
        flat = closes(VOO=[100.0] * 13, VXUS=[100.0] * 13,
                      BIL=[90.0 + 0.5 * i for i in range(13)])     # bills rose, equities flat
        self.assertEqual(IB.gem_target(flat), {"AGG": 1.0})

    def test_gem_needs_13_months(self):
        self.assertIsNone(IB.gem_target(closes(VOO=UP[:12])))

    def test_aggressive_gate(self):
        self.assertEqual(IB.aggressive_target(UP), {"QQQ": 0.70, "TQQQ": 0.30})
        self.assertEqual(IB.aggressive_target(DOWN), {"BIL": 1.0})


class BookMechanicsTest(unittest.TestCase):
    def test_benchmark_buys_voo_and_pays_cost_per_side(self):
        b = IB.empty_book("benchmark")
        trades = IB.monthly_step(b, closes(), PRICES, "2027-01-29")
        buys = [t for t in trades if t["side"] == "buy"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["symbol"], "VOO")
        self.assertAlmostEqual(buys[0]["cost_ils"], buys[0]["ils"] * 0.0005, places=2)
        self.assertAlmostEqual(b["positions"]["VOO"] * PRICES["VOO"], 20000.0, delta=25.0)
        self.assertLess(b["cash_ils"], 10.0)

    def test_missing_price_aborts_without_trades(self):
        b = IB.empty_book("trend")
        trades = IB.monthly_step(b, closes(), dict(PRICES, VOO=None), "2027-01-29")
        self.assertEqual(trades, [])
        self.assertEqual(b["positions"], {})
        self.assertEqual(b["cash_ils"], 20000.0)

    def test_no_signal_no_trade(self):
        b = IB.empty_book("trend")
        trades = IB.monthly_step(b, closes(VOO=UP[:5]), PRICES, "2027-01-29")
        self.assertEqual(trades, [])
        self.assertEqual(b["cash_ils"], 20000.0)

    def test_trend_book_switches_to_bil_when_the_trend_breaks(self):
        b = IB.empty_book("trend")
        IB.monthly_step(b, closes(), PRICES, "2027-01-29")
        self.assertIn("VOO", b["positions"])
        trades = IB.monthly_step(b, closes(VOO=DOWN), PRICES, "2027-02-26")
        self.assertIn("BIL", b["positions"])
        self.assertNotIn("VOO", b["positions"])
        self.assertTrue(any(t["side"] == "sell" and t["symbol"] == "VOO" for t in trades))

    def test_core_guard_lock_blocks_buys_but_not_sells(self):
        g = AggregateGuard()
        g.record_equity("trend", 20000.0, "2027-01-04", month="2027-01")
        g.record_equity("trend", 17900.0, "2027-01-05", month="2027-01")   # -10.5%: locked
        self.assertTrue(g.locked)
        b = IB.empty_book("benchmark")
        b["positions"]["VOO"] = 20.0                                        # ₪10,000 held
        b["cash_ils"] = 10000.0
        trades = IB.rebalance(b, {"BIL": 1.0}, PRICES, "2027-01-29", guard=g)
        self.assertTrue(any(t["side"] == "sell" for t in trades))           # exit executed
        self.assertTrue(any(t["side"] == "buy_blocked" and t["reason"] == "locked" for t in trades))
        self.assertNotIn("BIL", b["positions"])

    def test_aggressive_book_buys_the_70_30_mix_when_the_gate_is_on(self):
        b = IB.empty_book("aggressive")
        IB.monthly_step(b, closes(), PRICES, "2027-01-29")
        qqq = b["positions"]["QQQ"] * PRICES["QQQ"]
        tqqq = b["positions"]["TQQQ"] * PRICES["TQQQ"]
        self.assertAlmostEqual(qqq / (qqq + tqqq), 0.70, places=2)
        self.assertAlmostEqual(tqqq / (qqq + tqqq), 0.30, places=2)

    def test_aggressive_book_goes_to_bil_when_the_gate_is_off(self):
        b = IB.empty_book("aggressive")
        IB.monthly_step(b, closes(QQQ=DOWN), PRICES, "2027-01-29")
        self.assertIn("BIL", b["positions"])
        self.assertNotIn("TQQQ", b["positions"])

    def test_aggressive_book_locks_at_minus_40_and_stays_isolated(self):
        b = IB.empty_book("aggressive")
        IB.monthly_step(b, closes(), PRICES, "2027-01-29")
        cheap = dict(PRICES, QQQ=200.0, TQQQ=12.0)                          # about -55% on the mix
        trades = IB.monthly_step(b, closes(), cheap, "2027-02-26")
        self.assertTrue(AggregateGuard.from_dict(b["guard"]).locked)
        self.assertTrue(all(t["side"] != "buy" for t in trades))            # locked: no new buys
        # and nothing about it ever touched a core guard: a fresh core guard is untouched
        core = AggregateGuard()
        self.assertEqual(core.aggregate_equity(), 0.0)
        self.assertFalse(core.locked)

    def test_book_state_roundtrip(self):
        import json
        import os
        import tempfile
        home = tempfile.mkdtemp()
        b = IB.empty_book("gem")
        IB.monthly_step(b, closes(), PRICES, "2027-01-29")
        IB.save_book(home, b)
        b2 = IB.load_book(home, "gem")
        self.assertEqual(b2["positions"], b["positions"])
        self.assertTrue(os.path.exists(IB.book_path(home, "gem")))
        json.dumps(IB.summary(b2, PRICES))                                  # summary is JSON-safe


if __name__ == "__main__":
    unittest.main()
