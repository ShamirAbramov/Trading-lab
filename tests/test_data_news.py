import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.core import calendar as cal
from tradinglab.data.fx_boi import fetch_usd_ils, parse_boi_csv
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import (AlphaVantageProvider, CsvDirProvider, FallbackProvider, ProviderError,
                                       StooqProvider, SyntheticProvider, YahooProvider, build_chain, save_series)
from tradinglab.data.universe import load_universe, sector
from tradinglab.news.analyzer import NewsEngine, analyze, estimate_next_earnings
from tradinglab.news.sentiment import score
from tradinglab.news.sources import EdgarClient, FinnhubClient, RssClient, parse_rss

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
UTC = timezone.utc


def fx(name):
    with open(os.path.join(FIX, name), "rb") as f:
        return f.read()


class FakeTransport:
    """Maps URL substrings to fixture bytes; records calls; can raise."""
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        for k, v in self.routes.items():
            if k in url:
                if isinstance(v, Exception):
                    raise v
                return v
        raise HttpError(url, 404, "not routed")


def client(routes, **kw):
    t = FakeTransport(routes)
    return HttpClient(transport=t, sleep=lambda s: None, **kw), t


class TestHttp(unittest.TestCase):
    def test_retry_then_success(self):
        n = {"k": 0}

        def flaky(url, h, b, to):
            n["k"] += 1
            if n["k"] < 2:
                raise HttpError(url, 503, "busy")
            return b"ok"
        c = HttpClient(transport=flaky, sleep=lambda s: None)
        self.assertEqual(c.get("https://x.test/a"), b"ok")
        self.assertEqual(n["k"], 2)

    def test_no_retry_on_404_and_ua_sent(self):
        c, t = client({})
        with self.assertRaises(HttpError):
            c.get("https://x.test/missing")
        self.assertEqual(len(t.calls), 1)
        self.assertIn("TradingLab", t.calls[0][1]["User-Agent"])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            c, t = client({"x.test": b"data"}, cache_dir=d)
            c.get("https://x.test/a", ttl=60)
            c.get("https://x.test/a", ttl=60)
            self.assertEqual(len(t.calls), 1)


class TestProviders(unittest.TestCase):
    def test_stooq(self):
        c, t = client({"stooq.com": fx("stooq_aapl.csv")})
        s = StooqProvider(c).daily("AAPL", date(2025, 12, 1), date(2025, 12, 3))
        self.assertEqual(len(s), 3)
        self.assertEqual(s.source, "stooq")
        self.assertFalse(s.synthetic)
        self.assertEqual(s.bars[0].time.astimezone(cal.ET).hour, 9)
        self.assertIn("aapl.us", t.calls[0][0])
        c2, _ = client({"stooq.com": b"No data"})
        with self.assertRaises(ProviderError):
            StooqProvider(c2).daily("ZZZZ", date(2025, 1, 1), date(2025, 2, 1))

    def test_yahoo_daily_adjusted(self):
        c, _ = client({"yahoo": fx("yahoo_daily.json")})
        s = YahooProvider(c).daily("AAPL", date(2025, 12, 1), date(2025, 12, 3))
        self.assertEqual(len(s), 2)                 # null open on day 3 dropped
        self.assertAlmostEqual(s.bars[0].close, 280.071, places=3)
        self.assertTrue(s.adjusted)

    def test_yahoo_intraday_filters_premarket(self):
        c, _ = client({"yahoo": fx("yahoo_5m.json")})
        s = YahooProvider(c).intraday("AAPL", "5m", 5)
        self.assertEqual(len(s), 2)
        self.assertEqual(s.bars[0].time.astimezone(cal.ET).strftime("%H:%M"), "09:30")

    def test_yahoo_intraday_tel_aviv_keeps_its_own_hours(self):
        # Tel Aviv trades 10:00-17:25 Israel time: its morning bars must not be cut by the NYSE session filter
        from datetime import datetime, timezone
        ts = [int(datetime(2026, 12, 10, h, m, tzinfo=timezone.utc).timestamp()) for h, m in ((8, 0), (8, 5), (14, 30))]
        js = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Jerusalem"}, "timestamp": ts,
                                    "indicators": {"quote": [{"open": [100.0, 101.0, 105.0], "high": [102.0, 102.0, 106.0],
                                                              "low": [99.0, 100.0, 104.0], "close": [101.0, 101.5, 105.5],
                                                              "volume": [1000, 900, 800]}]}}], "error": None}}
        s = YahooProvider.parse("CAMT.TA", js, "5m")
        self.assertEqual(len(s), 3)
        self.assertEqual(s.bars[0].time.hour, 8)          # the real Tel Aviv open, not 14:30 UTC
        self.assertEqual(s.bars[0].open, 100.0)
        js["chart"]["result"][0]["meta"] = {}             # no meta: the .TA suffix alone is enough
        self.assertEqual(len(YahooProvider.parse("CAMT.TA", js, "5m")), 3)
        # daily: a Tel Aviv session on a US holiday (Christmas) is kept; a US listing's is not
        xmas = int(datetime(2025, 12, 25, 8, 0, tzinfo=timezone.utc).timestamp())
        jd = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Jerusalem"}, "timestamp": [xmas],
                                    "indicators": {"quote": [{"open": [10.0], "high": [11.0], "low": [9.5], "close": [10.5],
                                                              "volume": [5000]}]}}], "error": None}}
        self.assertEqual(len(YahooProvider.parse("CAMT.TA", jd, "1d")), 1)
        jd["chart"]["result"][0]["meta"] = {"exchangeTimezoneName": "America/New_York"}
        self.assertEqual(len(YahooProvider.parse("CAMT", jd, "1d")), 0)

    def test_yahoo_error(self):
        c, _ = client({"yahoo": fx("yahoo_err.json")})
        with self.assertRaises(ProviderError):
            YahooProvider(c).daily("XXXX", date(2025, 1, 1), date(2025, 2, 1))

    def test_alphavantage(self):
        c, _ = client({"function=TIME_SERIES_DAILY": fx("av_daily.csv"), "TIME_SERIES_INTRADAY": fx("av_5m.csv")})
        av = AlphaVantageProvider(key="demo", http=c)
        d = av.daily("AAPL", date(2025, 12, 1), date(2025, 12, 31))
        self.assertEqual([b.close for b in d.bars], [285.2, 281.0])  # sorted ascending
        i = av.intraday("AAPL", "5m")
        self.assertEqual(i.bars[0].time.astimezone(cal.ET).strftime("%H:%M"), "09:30")  # end-stamp -> start
        c2, _ = client({"alphavantage": fx("av_limit.json")})
        with self.assertRaises(ProviderError):
            AlphaVantageProvider(key="demo", http=c2).daily("AAPL", date(2025, 1, 1), date(2025, 2, 1))
        self.assertFalse(AlphaVantageProvider(key=None).available() and not os.environ.get("ALPHAVANTAGE_API_KEY"))

    def test_fallback_chain_and_synthetic_guard(self):
        c, _ = client({"stooq.com": b"No data", "yahoo": fx("yahoo_daily.json")})
        chain = FallbackProvider([StooqProvider(c), YahooProvider(c)])
        s = chain.daily("AAPL", date(2025, 12, 1), date(2025, 12, 3))
        self.assertEqual(s.source, "yahoo")
        self.assertIn("AAPL", chain.errors)
        with self.assertRaises(ValueError):
            FallbackProvider([StooqProvider(c), SyntheticProvider()])
        with self.assertRaises(ValueError):
            build_chain(["nope"])

    def test_synthetic_labeled_and_on_sessions(self):
        sp = SyntheticProvider(seed=1)
        d = sp.daily("AAPL", date(2025, 12, 1), date(2025, 12, 31))
        self.assertTrue(d.synthetic)
        self.assertEqual(d.source, "synthetic")
        self.assertTrue(all(cal.is_trading_day(b.time.astimezone(cal.ET).date()) for b in d.bars))
        self.assertNotIn(date(2025, 12, 25), [b.time.astimezone(cal.ET).date() for b in d.bars])
        i = sp.intraday("AAPL", "5m", 3, end=date(2025, 11, 28))
        last_day = [b for b in i.bars if b.time.astimezone(cal.ET).date() == date(2025, 11, 28)]
        self.assertEqual(len(last_day), 42)  # early close 13:00 -> 3.5h of 5m bars
        self.assertEqual(sp.daily("AAPL", date(2025, 1, 1), date(2025, 2, 1)).bars,
                         SyntheticProvider(seed=1).daily("AAPL", date(2025, 1, 1), date(2025, 2, 1)).bars)

    def test_csv_roundtrip_keeps_synthetic_flag(self):
        with tempfile.TemporaryDirectory() as d:
            s = SyntheticProvider().daily("MSFT", date(2025, 1, 1), date(2025, 3, 1))
            save_series(s, d)
            back = CsvDirProvider(d).daily("MSFT", date(2025, 1, 1), date(2025, 3, 1))
            self.assertTrue(back.synthetic)
            self.assertEqual(len(back), len(s))

    def test_boi(self):
        rates = parse_boi_csv(fx("boi.csv").decode())
        self.assertEqual(rates[date(2025, 12, 2)], 3.255)
        c, _ = client({"boi.gov.il": fx("boi.csv")})
        s = fetch_usd_ils(date(2025, 12, 1), date(2025, 12, 5), c)
        self.assertEqual(s.rate(date(2025, 12, 3)), 3.255)   # carry forward, no look-ahead
        c2, _ = client({})
        s2 = fetch_usd_ils(date(2025, 12, 1), date(2025, 12, 5), c2, fallback=3.3)
        self.assertTrue(s2.is_fixed)
        self.assertIn("unavailable", s2.source)

    def test_universe(self):
        self.assertIn("SPY", load_universe())
        self.assertEqual(load_universe("aapl, msft"), ["AAPL", "MSFT"])
        self.assertEqual(sector("NVDA"), "semis")


class TestNews(unittest.TestCase):
    def edgar(self):
        c, t = client({"company_tickers": fx("sec_tickers.json"), "CIK0000320193": fx("sec_submissions.json")})
        return EdgarClient(http=c), t

    def test_edgar(self):
        e, t = self.edgar()
        f = e.filings("AAPL")
        self.assertEqual(len(f), 5)
        self.assertEqual(f[1].items, ["2.02", "9.01"])
        self.assertTrue(f[1].url.startswith("https://www.sec.gov/Archives/edgar/data/320193/000032019325000100/"))
        self.assertEqual(e.cik("BRK-B"), 1067983)
        self.assertEqual(e.filings("SPY"), [])

    def test_rss_and_sentiment(self):
        h = parse_rss("AAPL", fx("rss.xml"), "yahoo")
        self.assertEqual(len(h), 3)
        s1, hits = score(h[0].title)
        self.assertGreater(s1, 0)
        self.assertIn("+beats", hits)
        self.assertLess(score(h[1].title)[0], 0)
        self.assertGreater(score("Apple did not miss on services")[0], 0)   # negation flips

    def test_analyze_point_in_time(self):
        e, _ = self.edgar()
        filings = e.filings("AAPL")
        heads = parse_rss("AAPL", fx("rss.xml"), "yahoo")
        # as of 2025-08-05: only the S-3 (dilution) and the 8-K 2.02/5.02 are visible
        r = analyze("AAPL", filings, heads, datetime(2025, 8, 5, tzinfo=UTC))
        keys = {f["key"] for f in r.flags}
        self.assertIn("dilution_risk", keys)
        self.assertIn("leadership_change", keys)
        self.assertNotIn("insider_filings", keys)           # Form 4 is from November: invisible
        self.assertEqual(r.headlines, [])                   # November headlines invisible
        self.assertEqual(r.earnings_source, "estimate")
        self.assertEqual(estimate_next_earnings(filings, date(2025, 11, 1)), date(2025, 10, 30) + timedelta(days=91))

    def test_engine_with_finnhub_and_failures(self):
        e, _ = self.edgar()
        c, _ = client({"calendar/earnings": fx("finnhub_earn.json"), "company-news": fx("finnhub_news.json"),
                       "yahoo": fx("rss.xml"), "news.google": HttpError("g", 503, "down")})
        with tempfile.TemporaryDirectory() as d:
            ne = NewsEngine(e, RssClient(c), FinnhubClient("k", c), cache_dir=d)
            r = ne.report("AAPL", as_of=datetime(2026, 1, 27, tzinfo=UTC))
            self.assertEqual(r.earnings_date, "2026-01-29")
            self.assertEqual(r.earnings_source, "confirmed")
            self.assertTrue(r.blackout(date(2026, 1, 28)))
            self.assertIn("earnings_soon", {f["key"] for f in r.flags})
            self.assertTrue(os.path.exists(os.path.join(d, "AAPL.json")))
        dead, _ = client({})
        r2 = NewsEngine(EdgarClient(http=dead), RssClient(dead)).report("AAPL")
        self.assertEqual(r2.risk_level, "unknown")
        self.assertTrue(r2.errors)


if __name__ == "__main__":
    unittest.main()
