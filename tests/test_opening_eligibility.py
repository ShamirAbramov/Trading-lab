from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import _path  # noqa
from tradinglab import market_eligibility as market
from tradinglab import opening_watch_replay as replay
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar


class PointInTimeEligibility(unittest.TestCase):
    def setUp(self):
        self.day = date(2025, 10, 1)
        self.open, self.close = cal.session(self.day)

    def check(self, row):
        return market.decision(row, self.open, 10e9, 100e6)["state"]

    def test_size_liquidity_security_type_and_point_in_time(self):
        prior = self.open - timedelta(minutes=1)
        self.assertEqual(self.check((prior, "common_stock", 15e9, 101e6)), "eligible")
        self.assertEqual(self.check((self.open, "common_stock", 15e9, 101e6)), "not_known_before_open")
        self.assertEqual(self.check((prior, "common_stock", 8e9, 101e6)), "below_size_floor")
        self.assertEqual(self.check((prior, "common_stock", 15e9, 99e6)), "below_liquidity_floor")
        self.assertEqual(self.check((prior, "etf", 15e9, 101e6)), "not_common_stock")
        self.assertEqual(self.check((prior, "common_stock", None, 101e6)), "missing_reference")
        self.assertEqual(self.check(None), "no_snapshot")

    def test_equity_filter_applies_before_any_research_signal(self):
        args = SimpleNamespace(begin=self.day, end=self.day, holdout_from=self.day, feed_lag=0,
                               window=60, history=20, min_history=5, min_market_cap_usd=10e9,
                               min_median_dollar_volume_usd=100e6, capital=6000.)
        one_day = {
            self.open + replay.M * i: replay.Candle(Bar(self.open + replay.M * i, 100., 100., 100., 100., 100.))
            for i in range(int((self.close-self.open) / replay.M))
        }
        ineligible = {("AAA", self.day): (self.open - replay.M, "common_stock", 1e9, 101e6)}
        with patch.object(replay, "signal") as signal:
            report, _ = replay.evaluate({("AAA",self.day):one_day}, {}, {}, {"AAA"}, args, ineligible)
        signal.assert_not_called()
        sub = report["holdout_replay"]
        self.assertEqual(sub["coverage"]["universe_below_size_floor"], 1)
        self.assertEqual(sub["session_summary"]["no_eligible_symbols"], 1)
        self.assertEqual(sub["session_summary"]["testable_with_no_priced_confirmed_long"], 0)

    def test_eligible_symbol_without_data_is_not_a_zero_trade_test(self):
        args = SimpleNamespace(begin=self.day, end=self.day, holdout_from=self.day, feed_lag=0,
                               min_market_cap_usd=10e9, min_median_dollar_volume_usd=100e6, capital=4000.)
        good = {("AAA", self.day): (self.open - replay.M, "common_stock", 15e9, 101e6)}
        report, records = replay.evaluate({}, {}, {}, {"AAA"}, args, good)
        result = report["holdout_replay"]
        self.assertEqual(result["coverage"]["absent_symbol_sessions"], 1)
        self.assertEqual(result["session_summary"]["eligible_without_complete_or_warmed_data"], 1)
        self.assertEqual(result["session_summary"]["no_eligible_symbols"], 0)
        self.assertEqual(records[0]["market_eligibility"]["state"], "eligible")

    def test_rejects_duplicates_and_naive_timestamp(self):
        with TemporaryDirectory() as d:
            p = Path(d, "market.csv")
            header = "symbol,session,available_at,security_type,market_cap_usd,median_dollar_volume_20d_usd\n"
            valid = "AAA,2025-10-01,2025-10-01T12:00:00+00:00,common_stock,12000000000,110000000\n"
            p.write_text(header+valid, encoding="utf-8")
            snapshot, digest = market.load_snapshot(p, replay.timestamp)
            self.assertEqual(self.check(snapshot["AAA", self.day]), "eligible")
            self.assertEqual(len(digest), 64)
            p.write_text(header+valid+valid, encoding="utf-8")
            with self.assertRaises(ValueError):
                market.load_snapshot(p, replay.timestamp)
            p.write_text(header+valid.replace("+00:00",""), encoding="utf-8")
            with self.assertRaises(ValueError):
                market.load_snapshot(p, replay.timestamp)
