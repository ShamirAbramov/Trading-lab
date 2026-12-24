import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.core.bars import Bar
from tradinglab.data.providers import AlpacaProvider, FallbackProvider, ProviderError, build_chain


class FakeData:
    def __init__(self, available=True):
        self.available = available
        self.asked = []

    def bars(self, syms, tf, start, end, feed="sip"):
        self.asked.append((tf, feed))
        t = datetime(2026, 12, 11, 14, 30, tzinfo=timezone.utc)           # 09:30 ET, a regular session
        pre = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)          # 07:00 ET, pre-market
        return {syms[0]: [Bar(pre, 10, 10, 10, 10, 5), Bar(t, 10, 11, 9.5, 10.5, 1000)]}


class AlpacaProviderTest(unittest.TestCase):
    def test_same_interface_session_only(self):
        p = AlpacaProvider(FakeData())
        self.assertTrue(p.available())
        s = p.intraday("AAPL", "5m", 5)
        self.assertEqual(len(s.bars), 1)                   # pre-market bar left out, like Yahoo's regular series
        self.assertEqual(s.source, "alpaca")
        self.assertTrue(s.adjusted)
        d = p.daily("AAPL", date(2026, 12, 1), date(2026, 12, 11))
        self.assertEqual(len(d.bars), 1)                   # one bar per day

    def test_off_without_keys_and_in_chain(self):
        self.assertFalse(AlpacaProvider(FakeData(available=False)).available())
        with self.assertRaises(ProviderError):
            AlpacaProvider(FakeData()).intraday("AAPL", "2m", 1)
        self.assertIsInstance(build_chain(["yahoo", "alpaca"]), FallbackProvider)   # no keys here: Yahoo only


if __name__ == "__main__":
    unittest.main()
