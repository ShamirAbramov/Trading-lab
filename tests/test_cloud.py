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


if __name__ == "__main__":
    unittest.main()
