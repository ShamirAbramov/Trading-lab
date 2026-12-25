import unittest
from datetime import datetime, timezone
from unittest import mock

from tradinglab.data import providers as P

IL = "Asia/Jerusalem"


def js(closes, days, rmt_utc, price=2799.0):
    ts = [int(datetime(2026, 12, d, 8, 0, tzinfo=timezone.utc).timestamp()) for d in days]
    n = len(days)
    return {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": IL, "regularMarketPrice": price, "regularMarketTime": int(rmt_utc.timestamp()),
                 "regularMarketDayHigh": 2840.0, "regularMarketDayLow": 2790.0, "regularMarketVolume": 123456},
        "timestamp": ts,
        "indicators": {"quote": [{"open": [2700.0] * n, "high": [2850.0] * n, "low": [2690.0] * n, "close": closes,
                                  "volume": [1000] * n}]}}]}}


AT_CLOSE_22 = datetime(2026, 12, 22, 15, 24, tzinfo=timezone.utc)        # 17:24 Israel, the 22.12 session's last trade
MORNING_23 = datetime(2026, 12, 23, 7, 16, tzinfo=timezone.utc)          # the plan's run, 09:16 Israel


class TaseYesterdayClose(unittest.TestCase):
    def parse(self, closes, days, now, rmt=AT_CLOSE_22):
        with mock.patch.object(P, "_now", lambda: now):
            return P.YahooProvider.parse("ESLT.TA", js(closes, days, rmt), "1d")

    def test_missing_close_filled_next_morning(self):
        s = self.parse([2727.99, 2830.0, None], (18, 21, 22), MORNING_23)
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-22")
        self.assertEqual(s.bars[-1].close, 2799.0)

    def test_missing_bar_added_next_morning(self):
        s = self.parse([2727.99, 2830.0], (18, 21), MORNING_23)
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-22")
        self.assertEqual((s.bars[-1].close, s.bars[-1].high, s.bars[-1].low), (2799.0, 2840.0, 2790.0))

    def test_same_day_not_filled(self):                     # the session may still be trading: leave it out
        s = self.parse([2727.99, 2830.0, None], (18, 21, 22), datetime(2026, 12, 22, 13, 0, tzinfo=timezone.utc),
                       rmt=datetime(2026, 12, 22, 12, 59, tzinfo=timezone.utc))
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-21")

    def test_complete_series_untouched(self):
        s = self.parse([2727.99, 2830.0, 2801.0], (18, 21, 22), MORNING_23)
        self.assertEqual([b.close for b in s.bars][-1], 2801.0)
        self.assertEqual(len(s.bars), 3)

    def test_stamp_older_than_last_bar_adds_nothing(self):
        s = self.parse([2727.99, 2830.0, 2801.0], (18, 21, 22), MORNING_23, rmt=datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(len(s.bars), 3)

    def test_us_listing_unaffected(self):
        with mock.patch.object(P, "_now", lambda: MORNING_23):
            j = js([700.0, 710.0], (18, 21), AT_CLOSE_22)
            j["chart"]["result"][0]["meta"]["exchangeTimezoneName"] = "America/New_York"
            s = P.YahooProvider.parse("SPY", j, "1d")
        self.assertEqual(len(s.bars), 2)


if __name__ == "__main__":
    unittest.main()
