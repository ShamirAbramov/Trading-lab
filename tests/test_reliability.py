"""Regression tests for unattended-operation failure modes found in the reliability review."""
import json
import os
import tempfile
import unittest
from datetime import date, datetime, time, timedelta, timezone

import _path  # noqa: F401
from tradinglab.alerts import AlertHub, FileNotifier, NtfyNotifier
from tradinglab.cloud import Cloud
from tradinglab.config import Workspace
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series
from tradinglab.core.io import read_json, write_json
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import ProviderError, SyntheticProvider
from tradinglab.engine.engine import Engine, EngineConfig, _split_ratio
from tradinglab.engine.risk import RiskConfig
from tradinglab.paper import PaperBook

from test_cloud import StandIn, offline_http, close_of

UTC = timezone.utc
SYMS = ["AAPL", "MSFT", "JPM", "XOM"]


class Flaky(StandIn):
    """Real-data stand-in where chosen symbols fail on chosen days."""
    def __init__(self, fail=None, **kw):
        super().__init__(**kw)
        self.fail = fail or {}
        self.today = None

    def daily(self, symbol, start, end):
        if (symbol, end) in self.fail:
            raise ProviderError("429 simulated")
        return super().daily(symbol, start, end)


def ws_tmp(d):
    ws = Workspace(d)
    ws.init()
    ws.config["fx"]["source"] = "fixed"
    ws.config["risk"]["swing"] = {"min_avg_dollar_volume": 0}
    return ws


class TestWatermark(unittest.TestCase):
    def run_days(self, prov, days, d):
        ws = ws_tmp(d)
        b = PaperBook(ws, "swing")
        b.create(prov, SYMS, now=close_of(days[0]))
        for day in days[1:]:
            b.step(prov, now=close_of(day), log=lambda *a: None)
        return b

    def test_missed_symbol_bar_is_not_lost(self):
        days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 20)))
        bad = days[4]
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            flaky = self.run_days(Flaky({("MSFT", bad)}, seed=2), days, d1)
            clean = self.run_days(Flaky({}, seed=2), days, d2)
            self.assertEqual(flaky.engine.state["MSFT"].bars, clean.engine.state["MSFT"].bars)
            self.assertEqual([t["entry_time"] for t in flaky.engine.trades], [t["entry_time"] for t in clean.engine.trades])

    def test_persistently_failing_symbol_is_dropped_as_stale(self):
        days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 20)))
        fail = {("XOM", dd) for dd in days[3:]}
        with tempfile.TemporaryDirectory() as d:
            b = self.run_days(Flaky(fail, seed=2), days, d)
            self.assertIn("XOM", b.meta["stale_symbols"])
            self.assertEqual(cal.to_et(b.engine.last_time).date(), days[-1])   # the book kept moving

    def test_long_dead_symbol_leaves_the_book(self):
        # a delisted name (ROKU: no data from any source for days) must not stay "stale" forever,
        # but a symbol the book still holds is never dropped
        import tradinglab.paper as paper
        days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 20)))
        old, paper.DROP_AFTER_RUNS = paper.DROP_AFTER_RUNS, 5
        try:
            with tempfile.TemporaryDirectory() as d:
                b = self.run_days(Flaky({("JPM", dd) for dd in days[3:]}, seed=2), days, d)
                self.assertNotIn("JPM", b.engine.state)
                self.assertNotIn("JPM", b.meta["stale_symbols"])
                self.assertIn("JPM", b.meta["dropped"])
                self.assertIn("AAPL", b.engine.state)
                self.assertEqual(cal.to_et(b.engine.last_time).date(), days[-1])
            with tempfile.TemporaryDirectory() as d:        # seed 2 holds XOM: it stays, reported as stale
                b = self.run_days(Flaky({("XOM", dd) for dd in days[3:]}, seed=2), days, d)
                self.assertIn("XOM", b.engine.portfolio.positions)
                self.assertIn("XOM", b.engine.state)
                self.assertIn("XOM", b.meta["stale_symbols"])
        finally:
            paper.DROP_AFTER_RUNS = old

class TestSplitsAndConfig(unittest.TestCase):
    def test_split_ratio(self):
        self.assertEqual(_split_ratio(400, 100.5), 4)
        self.assertEqual(_split_ratio(100, 1000), 0.1)
        self.assertIsNone(_split_ratio(100, 70))

    def test_held_position_rescaled_on_split(self):
        from test_engine import SCRIPT, daily, swing_cfg, Buy
        s = daily("AAA", [(400, 401, 399, 400), (400, 401, 399, 400), (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100)])
        SCRIPT.clear()
        SCRIPT[("AAA", 0)] = Buy(stop_pct=0.01, target_r=None)
        e = Engine(swing_cfg(), ["script_swing"], ["AAA"])
        e.feed([s], until=s.bars[2].time)
        p = e.portfolio.positions["AAA"]
        self.assertAlmostEqual(p.entry, 100, places=6)
        self.assertAlmostEqual(p.stop, 99, places=6)
        self.assertEqual(p.qty % 4, 0)   # share count multiplied by the split factor
        self.assertEqual(e.trades, [])            # no fake gap-stop
        self.assertTrue(any("פיצול" in ev["message"] for ev in e.events))

    def test_config_reapplied_after_load(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_tmp(d)
            sp = StandIn(seed=1)
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 10)))
            PaperBook(ws, "swing").create(sp, SYMS, now=close_of(days[0]))
            ws.config["risk"]["swing"] = {"max_positions": 1, "min_avg_dollar_volume": 0}
            ws.config["strategies"]["swing"] = ["donchian", "high52"]
            ws.save()
            b = PaperBook(Workspace(d), "swing").load()
            self.assertEqual(b.engine.cfg.risk.max_positions, 1)
            self.assertEqual([n for n, _ in b.engine.strategy_specs], ["donchian", "high52"])
            self.assertEqual(sorted(b.engine.state["AAPL"].strats), ["donchian", "high52"])


class TestPersistence(unittest.TestCase):
    def test_atomic_and_corrupt_tolerant(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            write_json(p, {"a": 1})
            self.assertEqual(read_json(p), {"a": 1})
            open(p, "w").write('{"a": 1')                    # truncated
            self.assertEqual(read_json(p, {}), {})
            self.assertTrue(any(f.startswith("x.json.corrupt") for f in os.listdir(d)))

    def test_corrupt_meta_and_alert_state_do_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_tmp(d)
            sp = StandIn(seed=1)
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 10)))
            PaperBook(ws, "swing").create(sp, SYMS, now=close_of(days[0]))
            open(os.path.join(d, "paper", "swing", "meta.json"), "w").write("{bro")
            open(os.path.join(d, "alerts_sent.json"), "w").write("[1,")
            b = PaperBook(ws, "swing").load()
            hub = AlertHub([FileNotifier(os.path.join(d, "a.log"))], state_path=os.path.join(d, "alerts_sent.json"))
            b.step(sp, now=close_of(days[3]), alerts=hub, log=lambda *a: None)
            self.assertTrue(b.meta.get("recovered_meta"))

    def test_no_duplicate_start_alert_and_trimmed_events(self):
        with tempfile.TemporaryDirectory() as d:
            ws = ws_tmp(d)
            sp = StandIn(seed=1)
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 10)))
            b = PaperBook(ws, "swing")
            b.create(sp, SYMS, now=close_of(days[0]))
            r = b.step(sp, now=close_of(days[1]), log=lambda *a: None)
            self.assertFalse(any(ev["kind"] == "start" for ev in r["events"]))
            b.engine.events = b.engine.events * 2000
            b.engine.trim()
            self.assertLessEqual(len(b.engine.events), 3000)


class TestAlertsDelivery(unittest.TestCase):
    def test_failed_phone_send_is_retried_next_time(self):
        calls = {"n": 0}

        def flaky(url, h, body, t):
            calls["n"] += 1
            if calls["n"] == 1:
                raise HttpError(url, 500, "down")
            return b"{}"
        with tempfile.TemporaryDirectory() as d:
            mk = lambda: AlertHub([FileNotifier(os.path.join(d, "a.log")),  # noqa: E731
                                   NtfyNotifier("topic-abcdefgh", http=HttpClient(transport=flaky, retries=0,
                                                                                  sleep=lambda s: None))],
                                  quiet_hours=None, state_path=os.path.join(d, "s.json"))
            mk().notify("entry", "A", "B", key="k1", phone=True)       # phone fails -> not marked sent
            self.assertTrue(mk().notify("entry", "A", "B", key="k1", phone=True))
            self.assertFalse(mk().notify("entry", "A", "B", key="k1", phone=True))   # delivered once, then deduped
            self.assertIsInstance(read_json(os.path.join(d, "s.json")), dict)
            recs = [json.loads(x) for x in open(os.path.join(d, "a.log"), encoding="utf-8")]
            self.assertFalse(recs[0]["phone"])                 # the failed try is not shown as "sent to phone"
            self.assertIn("ntfy", recs[0]["phone_error"])
            self.assertTrue(recs[1]["phone"])                  # the retry that got through is
            self.assertNotIn("phone_error", recs[1])


class TestCloudHealth(unittest.TestCase):
    def test_failure_recorded_and_raised(self):
        class Boom(StandIn):
            def daily(self, *a, **k):
                raise RuntimeError("provider exploded")
        with tempfile.TemporaryDirectory() as d:
            c = Cloud(os.path.join(d, "lab"), now=close_of(date(2025, 10, 1)), provider=Boom(), http=offline_http())
            c.ws.config["fx"]["source"] = "fixed"
            with self.assertRaises(RuntimeError):
                c.run("swing")
            h = read_json(os.path.join(d, "lab", "health.json"))
            self.assertIn("provider exploded", h["swing"]["error"])
            self.assertEqual(h["swing"]["fails"], 1)
            self.assertIsNone(c.ws.config["ui"]["token"])

    def test_research_refuses_partial_data(self):
        class Half(StandIn):
            def daily(self, symbol, start, end):
                if symbol in ("MSFT", "JPM"):
                    raise ProviderError("down")
                return super().daily(symbol, start, end)
        with tempfile.TemporaryDirectory() as d:
            c = Cloud(os.path.join(d, "lab"), now=close_of(date(2025, 10, 1)), provider=Half(), http=offline_http())
            c.ws.config["universe"] = SYMS
            c.ws.config["fx"]["source"] = "fixed"
            with self.assertRaises(RuntimeError):
                c.research("swing", years=2)
            self.assertFalse(os.path.exists(os.path.join(d, "lab", "evidence_swing.json")))


if __name__ == "__main__":
    unittest.main()
