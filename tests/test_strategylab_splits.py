"""Split adjustment (item 31): forward and reverse splits confirmed by volume, unconfirmed jumps left alone."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar
from tradinglab.strategylab import data  # noqa: E402


def make(prices, vols):
    """One flat price and volume per day, 390 minutes each."""
    from datetime import date
    sessions = calendar.trading_days(date(2024, 1, 1), date(2025, 1, 1))
    days = np.array(list(sessions)[:len(prices)], dtype="datetime64[D]")
    mins = np.tile(np.arange(570, 960), len(prices))
    dates = np.repeat(days, 390)
    p = np.repeat(np.asarray(prices, float), 390)
    v = np.repeat(np.asarray(vols, float) / 390, 390)
    return data.from_minutes("X", mins, dates, p, p, p, p, v)


class Splits(unittest.TestCase):
    def test_forward_split_with_volume(self):
        sd = make([100] * 12 + [25] * 12, [1e6] * 12 + [4e6] * 12)
        self.assertEqual([k for _, k in sd.splits], [4])
        self.assertAlmostEqual(sd.C[0, -1], 25.0)
        self.assertAlmostEqual(sd.V[0].sum(), 4e6, delta=1)

    def test_drop_without_volume_is_not_a_split(self):
        sd = make([100] * 12 + [25] * 12, [1e6] * 24)
        self.assertEqual(sd.splits, [])
        self.assertEqual(sd.split_rejected[0][1:], (4, "fwd"))
        self.assertAlmostEqual(sd.C[0, -1], 100.0)

    def test_reverse_split_with_volume(self):
        sd = make([2] * 12 + [20] * 12, [1e7] * 12 + [1e6] * 12)
        self.assertEqual([k for _, k in sd.reverse_splits], [10])
        self.assertAlmostEqual(sd.C[0, -1], 20.0)
        self.assertAlmostEqual(sd.V[0].sum(), 1e6, delta=1)

    def test_jump_without_volume_drop_is_left(self):
        sd = make([2] * 12 + [20] * 12, [1e7] * 24)
        self.assertEqual(sd.reverse_splits, [])
        self.assertEqual(sd.split_rejected[0][1:], (10, "rev"))
        self.assertAlmostEqual(sd.C[0, -1], 2.0)

    def test_double_with_normal_volume_is_not_a_reverse_split(self):
        sd = make([50] * 12 + [100] * 12, [1e6] * 12 + [0.9e6] * 12)
        self.assertEqual(sd.reverse_splits, [])
        self.assertAlmostEqual(sd.C[0, -1], 50.0)

    def test_split_on_the_last_day_still_adjusted(self):
        sd = make([100] * 12 + [50], [1e6] * 12 + [2e6])
        self.assertEqual([k for _, k in sd.splits], [2])


if __name__ == "__main__":
    unittest.main()
