"""Scan time cap (owner 15.12): a day scan stops fetching at its budget and scans what it has; the most important
symbols (watchlist, movers, open radar trades) are fetched first."""
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.cloud import Cloud
from tradinglab.core import calendar as cal
from test_cloud import StandIn, offline_http


class Slow(StandIn):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.order = []

    def intraday(self, symbol, interval="5m", days=30, end=None):
        self.order.append(symbol)
        import time
        time.sleep(0.05)
        return super().intraday(symbol, interval, days, end=end)


class ScanTimeCap(unittest.TestCase):
    def test_budget_cuts_the_fetch_and_watchlist_comes_first(self):
        day = datetime(2025, 10, 1).date()
        now = cal.session(day)[0].astimezone(timezone.utc) + timedelta(hours=2)
        with tempfile.TemporaryDirectory() as d:
            prov = Slow(seed=3)
            c = Cloud(os.path.join(d, "lab"), now=now, provider=prov, http=offline_http())
            c.ws.config["universe"] = [f"S{i:03d}" for i in range(200)]
            c.ws.config["watchlist"] = ["ZZZW"]
            c.ws.config["fx"]["source"] = "fixed"
            os.environ["TRADINGLAB_SCAN_FETCH_SEC"] = "0.3"
            try:
                c.scan("day")
            finally:
                del os.environ["TRADINGLAB_SCAN_FETCH_SEC"]
            self.assertGreater(getattr(c, "last_scan_capped", 0), 0)
            self.assertLess(len(prov.order), 200)
            self.assertEqual(prov.order[0], "ZZZW")


if __name__ == "__main__":
    unittest.main()
