"""Cloud mode (GitHub Actions jobs + static Pages site)."""
import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.cloud import Cloud, build_site
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Series
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import SyntheticProvider

UTC = timezone.utc


class StandIn(SyntheticProvider):
    """Test double that pretends to be a real-data provider (cloud refuses synthetic data)."""
    synthetic = False

    def daily(self, symbol, start, end):
        s = super().daily(symbol, start, end)
        return Series(s.symbol, s.timeframe, s.bars, source="test-standin", synthetic=False)

    def intraday(self, symbol, interval="5m", days=30, end=None):
        s = super().intraday(symbol, interval, days, end=end)
        return Series(s.symbol, s.timeframe, s.bars, source="test-standin", synthetic=False)


def offline_http():
    def dead(url, h, b, t):
        raise HttpError(url, 404, "offline test")
    return HttpClient(transport=dead, sleep=lambda s: None, retries=0)


def close_of(d):
    return cal.session(d)[1].astimezone(UTC) + timedelta(minutes=40)


class TestCloud(unittest.TestCase):
    def test_refuses_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cloud(os.path.join(d, "lab"), now=close_of(date(2025, 10, 1)), provider=SyntheticProvider(),
                      http=offline_http())
            c.ws.config["universe"] = ["AAPL", "MSFT"]
            with self.assertRaises(ValueError):
                c.run("swing")

    def test_swing_cycle_and_site(self):
        with tempfile.TemporaryDirectory() as d:
            home = os.path.join(d, "lab")
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 20)))
            prov = StandIn(seed=4)
            for i, day in enumerate(days):
                c = Cloud(home, now=close_of(day), provider=prov, http=offline_http())
                c.ws.config["universe"] = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA"]
                c.ws.config["risk"]["swing"] = {"min_avg_dollar_volume": 0}
                c.ws.config["fx"]["source"] = "fixed"
                out = c.run("swing")
                self.assertEqual(out["session"], "post")
            st = json.load(open(os.path.join(home, "paper", "swing", "status.json"), encoding="utf-8"))
            self.assertTrue(st["exists"])
            self.assertFalse(st["synthetic"])
            self.assertEqual(st["last_bar"][:10], days[-1].isoformat())
            self.assertTrue(os.path.exists(os.path.join(home, "scans", "latest_swing.json")))
            site = build_site(home, os.path.join(d, "site"), "user/trading-lab")
            for f in ("index.html", "manifest.webmanifest", "data/overview.json", "data/paper_swing.json",
                      "data/scan_swing.json", "data/settings.json", "data/reports.json"):
                self.assertTrue(os.path.exists(os.path.join(site, f)), f)
            self.assertIn("Trading Lab", open(os.path.join(site, "index.html"), encoding="utf-8").read())
            page = open(os.path.join(site, "full.html"), encoding="utf-8").read()
            self.assertIn('name="tl-static"', page)
            self.assertIn('content="user/trading-lab"', page)
            ov = json.load(open(os.path.join(site, "data", "overview.json"), encoding="utf-8"))
            self.assertIn("swing", ov["books"])
            al = json.load(open(os.path.join(site, "data", "settings.json")))["alerts"]
            self.assertFalse({"telegram_token", "telegram_chat_id", "ntfy_topic"} & set(al))

    def test_day_mode_skips_when_closed(self):
        with tempfile.TemporaryDirectory() as d:
            sat = datetime(2025, 10, 4, 15, 0, tzinfo=UTC)
            c = Cloud(os.path.join(d, "lab"), now=sat, provider=StandIn(), http=offline_http())
            out = c.run("day")
            self.assertEqual(out["session"], "closed_day")
            self.assertNotIn("scan", out)

    def test_no_daily_summary_on_weekends(self):
        with tempfile.TemporaryDirectory() as d:
            sat = datetime(2025, 10, 4, 15, 0, tzinfo=UTC)
            c = Cloud(os.path.join(d, "lab"), now=sat, provider=StandIn(), http=offline_http())
            c.ws.config["universe"] = ["AAPL", "MSFT"]
            c.ws.config["fx"]["source"] = "fixed"
            called = []
            c.daily_summary = lambda hub: called.append(1)
            c.run("swing")
            self.assertEqual(called, [])

    def test_workflows_present(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for w in ("swing.yml", "day.yml", "research.yml", "control.yml"):
            txt = open(os.path.join(root, ".github", "workflows", w), encoding="utf-8").read()
            self.assertIn("workflow_dispatch", txt)
            self.assertNotIn("ntfy.sh/", txt)      # topic only via secrets


class TestSwingCoverage(unittest.TestCase):
    def test_expired_fetch_does_not_publish_or_advance_last_ok(self):
        from unittest.mock import patch
        from tradinglab.core.io import write_json
        with tempfile.TemporaryDirectory() as d:
            c = Cloud(os.path.join(d, "lab"), now=close_of(date(2025, 10, 1)),
                      provider=StandIn(), http=offline_http())
            c.ws.config["universe"] = ["AAPL", "MSFT"]
            c.ws.config["fx"]["source"] = "fixed"
            path = os.path.join(c.ws.home, "scans", "latest_swing.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            write_json(path, {"created": "2025-09-30T20:40:00+00:00"})
            with open(path, "rb") as f:
                old_scan = f.read()
            old_ok = "2025-09-30T20:40:00+00:00"
            hp = os.path.join(c.ws.home, "health.json")
            write_json(hp, {"swing": {"last_ok": old_ok, "fails": 0}})
            with patch.object(c, "_run", side_effect=lambda mode: c.scan(mode)), \
                    patch("tradinglab.cloud.SWING_FETCH_SEC", 0):
                with self.assertRaisesRegex(RuntimeError, "swing daily fetch incomplete"):
                    c.run("swing")
            with open(path, "rb") as f:
                self.assertEqual(f.read(), old_scan)
            with open(hp, encoding="utf-8") as f:
                health = json.load(f)["swing"]
            self.assertEqual(health["last_ok"], old_ok)
            self.assertEqual(health["fails"], 1)
            self.assertIn("capped", health["error"])



    def test_capped_prefix_resumes_only_missing_symbols(self):
        from unittest.mock import Mock, patch
        from tradinglab.core.bars import Bar
        from tradinglab.scanner import Scanner
        with tempfile.TemporaryDirectory() as d:
            now = close_of(date(2025, 10, 1))
            c = Cloud(os.path.join(d, "lab"), now=now, provider=StandIn(), http=offline_http())
            c.universe = lambda mode: ["AAPL", "MSFT"]
            c._pick_day_universe = Mock()
            seen = []
            def fetch(scanner, session_date, **kwargs):
                pending = kwargs["symbols"]
                seen.append(pending)
                sym = pending[0]
                scanner.errors = {"MSFT": "scan time cap"} if len(seen) == 1 else {}
                series = Series(sym, "1d", [Bar(cal.session(date(2025, 10, 1))[0], 1, 2, 1, 2, 50)],
                                source="test-standin")
                return {sym: series}
            with patch.object(Scanner, "fetch_daily", new=fetch), \
                    patch.object(Scanner, "scan_swing", side_effect=RuntimeError("screening reached")) as screening:
                with self.assertRaisesRegex(RuntimeError, "swing daily fetch incomplete"):
                    c.scan("swing")
                screening.assert_not_called()
                c._pick_day_universe.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "screening reached"):
                    c.scan("swing")
                self.assertEqual(set(screening.call_args.args[0]), {"AAPL", "MSFT"})
            self.assertEqual(seen, [["AAPL", "MSFT"], ["MSFT"]])


if __name__ == "__main__":
    unittest.main()
