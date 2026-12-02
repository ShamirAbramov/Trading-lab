"""Faster scanning: batched spark prices, 1-minute watch (breakouts/stops), onboarding new symbols."""
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.cloud import Cloud
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import SyntheticProvider, YahooProvider
from tradinglab.paper import PaperBook

UTC = timezone.utc


class StandIn(SyntheticProvider):
    synthetic = False

    def daily(self, symbol, start, end):
        s = super().daily(symbol, start, end)
        return Series(s.symbol, s.timeframe, s.bars, source="test", synthetic=False)

    end = None   # simulated "today" for intraday requests

    def intraday(self, symbol, interval="5m", days=30, end=None):
        s = super().intraday(symbol, interval, days, end=end or self.end)
        return Series(s.symbol, s.timeframe, s.bars, source="test", synthetic=False)


class FakeYahoo(YahooProvider):
    def __init__(self, prices):
        self.prices = prices
        self.calls = 0

    def spark(self, symbols, interval="1m"):
        self.calls += 1
        return {s: dict(price=self.prices[s], time=None, day_high=None) for s in symbols if s in self.prices}


def offline_http():
    def dead(url, h, b, t):
        raise HttpError(url, 404, "offline")
    return HttpClient(transport=dead, sleep=lambda s: None, retries=0)


class TestSpark(unittest.TestCase):
    def test_batches_of_20_and_fallback(self):
        urls = []

        def transport(url, h, b, t):
            urls.append(url)
            if "/v7/" in url:
                raise HttpError(url, 404, "gone")
            syms = url.split("symbols=")[1].split("&")[0].split(",")
            return json.dumps({"spark": {"result": [{"symbol": s, "response": [{"meta": {"regularMarketPrice": 10.0}}]}
                                                    for s in syms]}}).encode()
        y = YahooProvider(HttpClient(transport=transport, sleep=lambda s: None, retries=0))
        syms = [f"S{i}" for i in range(45)]
        got = y.spark(syms)
        self.assertEqual(len(got), 45)
        v8 = [u for u in urls if "/v8/finance/spark" in u]
        self.assertEqual(len(v8), 3)                      # 20 + 20 + 5
        self.assertTrue(all(len(u.split("symbols=")[1].split("&")[0].split(",")) <= 20 for u in v8))

    def test_parse_handles_nulls(self):
        js = {"spark": {"result": [{"symbol": "X", "response": [{"timestamp": [1, 2, 3],
                                                                  "indicators": {"quote": [{"close": [1.0, 2.0, None]}]}}]},
                                   {"symbol": "Y", "response": [{}]}]}}
        got = YahooProvider.parse_spark(js)
        self.assertEqual(got["X"]["price"], 2.0)
        self.assertNotIn("Y", got)


class TestWatch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "lab")

    def tearDown(self):
        self.tmp.cleanup()

    def cloud(self, now, prices):
        y = FakeYahoo(prices)
        c = Cloud(self.home, now=now, provider=y, http=offline_http())
        c.ws.config["alerts"]["quiet_hours"] = None
        return c, y

    def arm(self, c, day, orb=100.0, hod=101.0):
        from tradinglab.core.io import write_json
        write_json(os.path.join(c.ws.home, "market", "armed.json"),
                   dict(updated=c.now.isoformat(), levels={"AAA": dict(day=day, orb_high=orb, hod=hod, last=99.5, bars=6)}))

    def alerts_logged(self, c):
        p = os.path.join(c.ws.home, "alerts.log")
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""

    def test_orb_breakout_alert_once(self):
        d = date(2026, 1, 6)
        now = cal.session(d)[0].astimezone(UTC) + timedelta(minutes=40)
        c, y = self.cloud(now, {"AAA": 100.5})
        self.arm(c, d.isoformat())
        r = c.watch()
        self.assertEqual(r["breakouts"], ["AAA"])
        self.assertIn("פורצת את טווח הפתיחה", self.alerts_logged(c))
        c2, _ = self.cloud(now + timedelta(minutes=1), {"AAA": 100.6})
        c2.watch()
        self.assertEqual(self.alerts_logged(c2).count("פורצת את טווח הפתיחה"), 1)     # deduplicated

    def test_no_alert_below_level_or_when_closed(self):
        d = date(2026, 1, 6)
        now = cal.session(d)[0].astimezone(UTC) + timedelta(minutes=40)
        c, _ = self.cloud(now, {"AAA": 99.9})
        self.arm(c, d.isoformat())
        self.assertEqual(c.watch()["breakouts"], [])
        sat = datetime(2026, 1, 10, 16, 0, tzinfo=UTC)
        c3, y3 = self.cloud(sat, {"AAA": 200.0})
        self.assertIn("skipped", c3.watch())
        self.assertEqual(y3.calls, 0)

    def test_stop_hit_on_auto_position(self):
        from tradinglab.core.io import write_json
        d = date(2026, 1, 6)
        now = cal.session(d)[0].astimezone(UTC) + timedelta(minutes=90)
        c, _ = self.cloud(now, {"BBB": 48.0})
        write_json(os.path.join(c.ws.home, "paper", "swing", "status.json"),
                   dict(exists=True, portfolio=dict(positions=[dict(symbol="BBB", stop=50.0, target=60.0,
                                                                     opened="2026-01-05T14:30:00+00:00")])))
        c.watch()
        self.assertIn("ירדה לסטופ", self.alerts_logged(c))


class TestAddSymbols(unittest.TestCase):
    def test_new_symbols_are_warmed_and_trade(self):
        with tempfile.TemporaryDirectory() as d:
            from tradinglab.config import Workspace
            ws = Workspace(d)
            ws.init()
            ws.config["fx"]["source"] = "fixed"
            ws.config["risk"]["day"] = {"min_avg_dollar_volume": 0}
            prov = StandIn(seed=11)
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 24)))

            def close(x):             # the simulated "now"; real providers always answer "up to today"
                prov.end = x
                return cal.session(x)[1].astimezone(UTC) + timedelta(minutes=30)
            book = PaperBook(ws, "day")
            book.create(prov, ["AAPL", "MSFT"], now=close(days[0]))
            for x in days[1:5]:
                book.step(prov, now=close(x), log=lambda *a: None)
            uni = ["AAPL", "MSFT", "NVDA", "AMD"]
            book.step(prov, now=close(days[5]), log=lambda *a: None, universe=uni)
            self.assertEqual(sorted(book.engine.state), sorted(uni))
            st = book.engine.state["NVDA"]
            self.assertIsNotNone(st.last_close)                                      # warmed on history
            for x in days[6:]:
                book.step(prov, now=close(x), log=lambda *a: None, universe=uni)
            syms = {t["symbol"] for t in book.engine.trades}
            self.assertTrue(syms & {"NVDA", "AMD"} or book.engine.signals > 0)
            # indicators are warm at onboarding (not starting from zero)
            for name, strat in book.engine.state["NVDA"].strats.items():
                self.assertIsNotNone(strat.atr.value, name)
            self.assertTrue({"NVDA", "AMD"} & set(book.engine.last_signals))


if __name__ == "__main__":
    unittest.main()
