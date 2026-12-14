import unittest
from datetime import date

import _path  # noqa: F401
from tradinglab.data import hf_minute


class HfMinuteTest(unittest.TestCase):
    def test_split_ratio(self):
        self.assertEqual(hf_minute.split_ratio(506.19, 127.5), 4)      # AAPL 31.8.2020, unadjusted in the file
        self.assertEqual(hf_minute.split_ratio(1200.0, 121.0), 10)
        self.assertIsNone(hf_minute.split_ratio(100.0, 92.0))          # an ordinary 8% gap down
        self.assertIsNone(hf_minute.split_ratio(100.0, 140.0))         # gap up: never a split here

    def test_adjust_splits_back_adjusts_prices_and_volume(self):
        days = [(date(2020, 8, 27), [[1, 500.0, 505.0, 498.0, 504.0, 100.0]]),
                (date(2020, 8, 28), [[2, 504.0, 508.0, 500.0, 506.0, 100.0]]),
                (date(2020, 8, 31), [[3, 127.0, 131.0, 126.0, 129.0, 400.0]])]
        out, found = hf_minute.adjust_splits(days)
        self.assertEqual(found, [(date(2020, 8, 31), 4)])
        self.assertAlmostEqual(out[0][1][0][4], 126.0)
        self.assertAlmostEqual(out[1][1][0][5], 400.0)
        self.assertEqual(out[2][1][0][4], 129.0)

    def test_no_split_leaves_data_alone(self):
        days = [(date(2024, 1, 2), [[1, 10.0, 10.5, 9.9, 10.2, 5.0]]), (date(2024, 1, 3), [[2, 10.3, 10.4, 10.0, 10.1, 6.0]])]
        out, found = hf_minute.adjust_splits(days)
        self.assertEqual(found, [])
        self.assertEqual(out, days)

    def test_file_url(self):
        self.assertTrue(hf_minute.file_url("aapl").endswith("data/stocks/1m/A/AAPL.parquet"))


if __name__ == "__main__":
    unittest.main()
