import unittest
from datetime import datetime, timezone

from tradinglab import ml_tase
from tradinglab.core.bars import Bar


def bar(o, h, l, c, v):
    return Bar(datetime(2026, 1, 5, tzinfo=timezone.utc), o, h, l, c, v)


class BadBarTest(unittest.TestCase):
    def test_flags(self):
        prev = bar(100, 101, 99, 100.5, 1000)
        self.assertTrue(ml_tase.bad_bar(bar(100.5, 102, 100, 101, 900), prev))   # open copied from yesterday's close
        self.assertTrue(ml_tase.bad_bar(bar(101, 102, 100, 101, 0), prev))       # no volume
        self.assertTrue(ml_tase.bad_bar(bar(101, 101, 101, 101, 50), prev))      # flat day
        self.assertFalse(ml_tase.bad_bar(bar(101, 102, 100, 101.5, 900), prev))  # normal day


if __name__ == "__main__":
    unittest.main()
