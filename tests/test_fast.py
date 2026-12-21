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
        out = {}
        for s in symbols:
            if s in self.prices:
                v = self.prices[s]
                out[s] = dict(price=v[0], day_volume=v[1], time=None, day_high=None) if isinstance(v, tuple) \
                    else dict(price=v, time=None, day_high=None)
        return out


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
        import tradinglab.robot as rmod
        self._us, rmod.US_TRADING = rmod.US_TRADING, True

    def tearDown(self):
        self.tmp.cleanup()
        import tradinglab.robot as rmod
        rmod.US_TRADING = self._us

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

    def test_radar_breakout_alert_record_and_publishable(self):
        from tradinglab.core.io import read_json, write_json
        from tradinglab import tracking
        d = date(2026, 1, 6)
        now = cal.session(d)[0].astimezone(UTC) + timedelta(minutes=60)
        c, _ = self.cloud(now, {"AAA": (103.5, 1.2e6), "SPY": (499.0, 3e7)})
        # an earlier breakout today already closed as a winner -> breakout day -> A grade
        write_json(os.path.join(c.ws.home, "signals", "track_radar.json"), dict(mode="radar", signals=[dict(
            symbol="ZZZ", strategy="radar_b", signal_time=(now - timedelta(minutes=30)).isoformat(), status="closed",
            ret_final=1.5, exit_time=(now - timedelta(minutes=5)).isoformat(), ref_price=10, stop=9.8)]))
        write_json(os.path.join(c.ws.home, "market", "armed.json"), dict(updated=now.isoformat(), levels={
            "AAA": dict(day=d.isoformat(), orb_high=101.0, hod=103.0, vwap=101.8, atr5=0.4, prev_close=100.0,
                        adv=2e6, last=102.9, bars=12),
            "SPY": dict(day=d.isoformat(), orb_high=501, hod=502, vwap=500.0, atr5=0.5, prev_close=501, adv=7e7,
                        last=499.5, bars=12)}))
        r = c.watch()
        self.assertEqual(r["breakouts"], ["AAA"])
        self.assertIn("AAA · נפתחה עסקה מדומה", self.alerts_logged(c))
        ev = read_json(os.path.join(c.ws.home, "market", "radar.json"))["events"]
        self.assertEqual(ev[0]["symbol"], "AAA")
        self.assertEqual(len(tracking.load(c.ws.home, "radar")), 2)
        c2, _ = self.cloud(now + timedelta(minutes=1), {"AAA": (103.8, 1.3e6), "SPY": (499.0, 3.1e7)})
        c2.watch()                                                  # same level: no second alert, no second record
        self.assertEqual(self.alerts_logged(c2).count("AAA ·"), 1)
        self.assertEqual(len(tracking.load(c.ws.home, "radar")), 2)
        self.assertEqual(read_json(os.path.join(c.ws.home, "market", "radar.json"))["events"][0]["now"], 103.8)

    def test_fast_arm_revisits_yesterdays_mover_and_deduplicates(self):
        from unittest.mock import patch
        day = date(2026, 1, 6)
        op = cal.session(day)[0].astimezone(UTC)
        c, y = self.cloud(op + timedelta(minutes=20), {})
        bars = [Bar(op + timedelta(minutes=m), 100, 102, 99, 101, 1000) for m in (0, 5, 10)]
        y.intraday = unittest.mock.Mock(return_value=Series("AAA", "5m", bars))
        y.daily = unittest.mock.Mock(return_value=Series("AAA", "1d", []))
        with patch("tradinglab.data.market_universe.movers", return_value=[{"symbol": "AAA"}] * 2):
            got = c._fast_arm({"AAA": {"day": "2026-01-05"}, "BBB": {"day": str(day)}})
        self.assertEqual(got["AAA"]["day"], str(day))
        self.assertIn("BBB", got)
        self.assertEqual(y.intraday.call_count, 1)

    def test_tracking_only_alert_does_not_claim_buy(self):
        from tradinglab import robot
        from tradinglab.core.io import read_json, write_json
        robot.US_TRADING = False
        day = date(2026, 1, 6)
        now = cal.session(day)[0].astimezone(UTC) + timedelta(minutes=88)
        c, _ = self.cloud(now, {"AAA": (103.5, 1.2e6)})
        write_json(os.path.join(c.ws.home, "signals", "track_radar.json"), dict(mode="radar", signals=[dict(
            symbol="ZZZ", strategy="radar_b", signal_time=(now - timedelta(minutes=30)).isoformat(), status="closed",
            ret_final=1.5, exit_time=(now - timedelta(minutes=5)).isoformat(), ref_price=10, stop=9.8)]))
        write_json(os.path.join(c.ws.home, "market", "armed.json"), dict(levels={
            "AAA": dict(day=day.isoformat(), orb_high=101.0, hod=103.0, vwap=101.8, atr5=.4,
                        prev_close=100., adv=2e6, last=102.9, bars=12)}))
        c.watch()
        self.assertIn("AAA · למעקב בלבד", self.alerts_logged(c))
        self.assertIn("לא נפתחה עסקה", self.alerts_logged(c))
        self.assertNotIn("קונים", self.alerts_logged(c))
        ev = read_json(os.path.join(c.ws.home, "market", "radar.json"))["events"][0]
        self.assertFalse(ev["robot"]["ok"])
        self.assertEqual(robot.Robot(c.ws.home, c.ws.kill_switch).s["positions"], {})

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


class TestPremarketAndRegime(unittest.TestCase):
    def test_parse_premarket(self):
        js = {"chart": {"result": [{"meta": {"chartPreviousClose": 100.0, "currentTradingPeriod": {"regular": {"start": 1000}}},
                                    "timestamp": [900, 950, 1000, 1050],
                                    "indicators": {"quote": [{"close": [103.0, 104.0, 99.0, 98.0], "volume": [500, 700, 9, 9]}]}}]}}
        r = YahooProvider.parse_premarket(js)
        self.assertEqual((r["price"], r["gap_pct"], r["volume"]), (104.0, 4.0, 1200))   # regular-session bars ignored
        self.assertIsNone(YahooProvider.parse_premarket({"chart": {"result": []}}))

    def test_cloud_premarket_brief(self):
        class PM(FakeYahoo):
            def premarket(self, s):
                return {"AAA": dict(price=110.0, prev_close=100.0, gap_pct=10.0, volume=50000, time=None),
                        "BBB": dict(price=100.5, prev_close=100.0, gap_pct=0.5, volume=100, time=None)}.get(s)
        with tempfile.TemporaryDirectory() as d:
            day = date(2026, 1, 6)
            now = cal.session(day)[0].astimezone(UTC) - timedelta(minutes=30)
            c = Cloud(os.path.join(d, "lab"), now=now, provider=PM({}), http=offline_http())
            c.ws.config["universe_day"] = ["AAA", "BBB"]
            c.ws.config["alerts"]["quiet_hours"] = None
            r = c.premarket()
            self.assertEqual(r["gappers"], 1)
            self.assertTrue(r["brief_sent"])
            log = open(os.path.join(c.ws.home, "alerts.log"), encoding="utf-8").read()
            self.assertIn("לפני הפתיחה", log)
            self.assertIn("AAA +10.0%", log)
            ow = json.load(open(os.path.join(c.ws.home, "market", "open_watch.json")))
            self.assertEqual((ow["for"], list(ow["symbols"])), ("2026-01-06", ["AAA"]))     # armed at today's open
            early = Cloud(os.path.join(d, "lab"), now=now - timedelta(hours=6), provider=PM({}), http=offline_http())
            self.assertIn("skipped", early.premarket())

    def test_cloud_afterhours_feeds_tomorrow(self):
        class AH(FakeYahoo):
            def afterhours(self, s):
                return {"AAA": dict(price=92.0, close=100.0, chg_pct=-8.0, volume=40000, time=None)}.get(s)
        with tempfile.TemporaryDirectory() as d:
            day = date(2026, 1, 6)
            now = cal.session(day)[1].astimezone(UTC) + timedelta(minutes=80)
            c = Cloud(os.path.join(d, "lab"), now=now, provider=AH({}), http=offline_http())
            c.ws.config["universe_day"] = ["AAA", "BBB"]
            c.ws.config["alerts"]["quiet_hours"] = None
            r = c.afterhours()
            self.assertEqual((r["movers"], r["in_play"], r["brief_sent"]), (1, 1, True))
            ow = json.load(open(os.path.join(c.ws.home, "market", "open_watch.json")))
            self.assertEqual(ow["for"], "2026-01-07")                                   # next session
            late = Cloud(os.path.join(d, "lab"), now=now + timedelta(hours=4), provider=AH({}), http=offline_http())
            self.assertIn("skipped", late.afterhours())

    def test_regime_blocks_swing_entries_below_200dma(self):
        from tradinglab.engine.engine import Engine, EngineConfig
        from tradinglab.engine.risk import RiskConfig
        from tradinglab.strategies import STRATEGIES, Buy, Strategy

        class Always(Strategy):
            name, kind, title_he, params = "always_buy_test", "swing", "בדיקה", {}

            def on_bar(self, ctx):
                return None if ctx.in_position else Buy(stop_pct=0.05, target_r=1)
        STRATEGIES[Always.name] = Always
        try:
            def series(sym, prices):
                out, d = [], date(2024, 1, 2)
                for p in prices:
                    while not cal.is_trading_day(d):
                        d += timedelta(days=1)
                    out.append(Bar(datetime.combine(d, datetime.min.time().replace(hour=9, minute=30), cal.ET), p, p * 1.01, p * 0.99, p, 1e7))
                    d += timedelta(days=1)
                return Series(sym, "1d", out, source="test")
            bear = [300 - i * 0.5 for i in range(260)]           # SPY falling below its 200-day average
            cfg = lambda flt: EngineConfig(mode="swing", risk=RiskConfig(regime_filter=flt, min_avg_dollar_volume=0,  # noqa: E731
                                                                         max_per_sector=99, max_positions=9))
            off = Engine(cfg(False), ["always_buy_test"], ["SPY", "AAA"]).run([series("SPY", bear), series("AAA", [50] * 260)])
            on = Engine(cfg(True), ["always_buy_test"], ["SPY", "AAA"]).run([series("SPY", bear), series("AAA", [50] * 260)])
            self.assertGreater(len(off["trades"]), len(on["trades"]))
            self.assertIn("regime", on["risk"]["rejections"])
        finally:
            STRATEGIES.pop(Always.name, None)
