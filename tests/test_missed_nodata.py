"""Missed-moves report: no data must read as 'no data', never as '0 stocks rose'."""
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import missed  # noqa: E402


class _Fail:
    def intraday(self, sym, interval, days):
        raise RuntimeError("no data")


class _Empty:
    class _S:
        bars = []

    def intraday(self, sym, interval, days):
        return self._S()


class MissedNoData(unittest.TestCase):
    def _run(self, provider):
        with tempfile.TemporaryDirectory() as home:
            return missed.run(home, "us", provider, date(2026, 12, 14), ["AAA", "BBB"], {}, None, [],
                              datetime(2026, 12, 14, 21, 30, tzinfo=timezone.utc))

    def test_provider_errors_say_no_data(self):
        doc = self._run(_Fail())
        title, body = missed.phone_text(doc)
        self.assertIn("אין נתונים", title)
        self.assertNotIn("מניות עלו", title)
        self.assertIn("0 מתוך 2", body)

    def test_empty_series_say_no_data(self):
        doc = self._run(_Empty())
        self.assertEqual(doc["summary"]["stocks"], 0)
        title, _ = missed.phone_text(doc)
        self.assertIn("אין נתונים", title)

    def test_real_report_unchanged(self):
        doc = dict(market="us", movers=[], notes=[], summary=dict(stocks=5, movers_up=0, caught=0, all_signals=0,
                                                                  requested=5, received=5))
        title, _ = missed.phone_text(doc)
        self.assertIn("0 מניות עלו 3%+", title)


if __name__ == "__main__":
    unittest.main()
