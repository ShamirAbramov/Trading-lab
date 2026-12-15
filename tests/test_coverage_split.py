import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.brain import coverage

T0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def rows(minutes):
    return [[(T0 + timedelta(minutes=m)).isoformat(), 1, 1, 1, 1, 10] for m in minutes]


class FeedGapVsNoTrade(unittest.TestCase):
    def test_a_minute_missing_for_everyone_is_a_feed_gap_one_missing_alone_is_no_trade(self):
        full = [m for m in range(60) if m != 30]                    # minute 30 lost by the feed for all
        thin = [m for m in range(60) if m % 2 == 0 and m != 30]     # trades every other minute
        r = coverage.day_coverage({"A": rows(full), "B": rows(full), "C": rows(thin)})
        self.assertEqual(r["feed_gap_minutes"], 1)
        c = r["per_symbol"]["C"]
        self.assertEqual(c["feed_gap_minutes"], 1)
        self.assertEqual(c["no_trade_minutes"], c["missing"] - 1)
        self.assertTrue(c["thin"])                                  # thin stock, but the data itself is fine
        self.assertIn("C", r["thin_symbols"])


if __name__ == "__main__":
    unittest.main()
