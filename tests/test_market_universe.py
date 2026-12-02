import unittest

from tradinglab.data import market_universe as mu

NASDAQ = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
DOGZ|Dogness (International) Corporation - Class A Common Stock|S|N|N|100|N|N
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N
ZZZT|Test Co - Common Stock|S|Y|N|100|N|N
BADC|Bad Co - Common Stock|S|N|D|100|N|N
ABCDW|Some SPAC - Warrant|S|N|N|100|N|N
File Creation Time: 1202202612:00|||||||"""
OTHER = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
A|Agilent Technologies, Inc. Common Stock|N|A|N|100|N|A
SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY
BAC$K|Bank of America Preferred|N|BAC$K|N|100|N|BAC-K"""


class Http:
    def __init__(self, payload):
        self.payload = payload

    def get_json(self, url, headers=None, ttl=0):
        return self.payload


class MarketUniverseTest(unittest.TestCase):
    def test_directory_common_stocks_only(self):
        n = mu.parse_directory(NASDAQ, nasdaq_format=True)
        self.assertEqual(set(n), {"DOGZ", "AAPL"})
        self.assertEqual(n["AAPL"], "Apple Inc.")
        o = mu.parse_directory(OTHER, nasdaq_format=False)
        self.assertEqual(set(o), {"A"})

    def test_movers_filters(self):
        q = [dict(symbol="BIG", regularMarketPrice=50, regularMarketVolume=1e6, quoteType="EQUITY"),
             dict(symbol="PENNY", regularMarketPrice=0.6, regularMarketVolume=9e7, quoteType="EQUITY"),
             dict(symbol="THIN", regularMarketPrice=3, regularMarketVolume=1e5, quoteType="EQUITY"),
             dict(symbol="SMALL", regularMarketPrice=2.5, regularMarketVolume=4e6, quoteType="EQUITY"),
             dict(symbol="FUND", regularMarketPrice=20, regularMarketVolume=1e7, quoteType="ETF")]
        out = mu.movers(Http({"finance": {"result": [{"quotes": q}]}}))
        self.assertEqual([m["symbol"] for m in out], ["BIG", "SMALL"])

    def test_movers_survives_errors(self):
        class Bad:
            def get_json(self, *a, **k):
                raise OSError("down")
        self.assertEqual(mu.movers(Bad()), [])

    def test_small_cap_note(self):
        self.assertIn("$5", mu.small_cap_note(0.6, 3e4))
        self.assertIsNotNone(mu.small_cap_note(30, 5e6))
        self.assertIsNone(mu.small_cap_note(30, 5e8))


if __name__ == "__main__":
    unittest.main()
