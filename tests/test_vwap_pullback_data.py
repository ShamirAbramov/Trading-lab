"""No network: archive-intake edge cases tested with local synthetic minutes."""
import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from tradinglab.core import calendar
from tradinglab.vwap_pullback_data import open_archive

FIELDS = ["symbol", "group", "price_basis", "timestamp", "session_date", "open", "high", "low", "close", "volume"]


def rows(day, span=1.0, *, minutes=None):
    start, close = calendar.session(day)
    count = int((close - start).total_seconds() // 60) if minutes is None else minutes
    for minute in range(count):
        yield ["SPY", "etf", "split", (start + timedelta(minutes=minute)).isoformat(), day.isoformat(),
               100, 100 + span, 100, 100, 200]


class Input(unittest.TestCase):
    def open(self, series):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "test.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(series)
        return open_archive(path)

    def test_half_day_and_holiday_exclusion(self):
        early = date(2026, 11, 27)
        data = self.open(rows(early, minutes=390))
        [d] = list(data.sessions(date(2026, 11, 26), early))
        self.assertEqual((d.status, d.expected_minutes, d.observed_minutes, d.outside_regular_rows),
                         ("complete", 210, 210, 180))
        self.assertEqual(d.close.isoformat(), "2026-11-27T18:00:00+00:00")

    def test_duplicate_invalid_and_missing_data_explicit(self):
        day = date(2026, 12, 18)
        series = list(rows(day))
        series[1][-1] = "nan"
        data = self.open(series + series[:1])
        [bad] = list(data.sessions(day, day))
        self.assertEqual((bad.status, bad.invalid_rows, bad.duplicate_rows, bad.missing_minutes),
                         ("invalid_data", 1, 1, 1))
        self.assertEqual(bad.bars, ())
        [missing, bad2] = list(data.sessions(date(2026, 12, 17), day))
        self.assertEqual((missing.status, missing.expected_minutes, missing.missing_minutes), ("missing_data", 390, 390))
        self.assertEqual(bad2.status, "invalid_data")

    def test_wilder_prior_context_and_adjacent_period_checkpoint(self):
        days = list(calendar.trading_days(date(2026, 1, 2), date(2026, 2, 4)))[:20]
        series = [r for i, day in enumerate(days) if i != 18 for r in rows(day, span=2 if i == 15 else 1)]
        data = self.open(series)
        before = list(data.sessions(days[0], days[15]))
        self.assertIsNone(before[14].atr14)
        self.assertEqual(before[15].atr14, 1.0)
        after = list(data.sessions(days[16], days[-1]))
        self.assertAlmostEqual(after[0].atr14, (13 * 1 + 2) / 14)
        self.assertAlmostEqual(after[1].atr14, (13 * ((13 * 1 + 2) / 14) + 1) / 14)
        self.assertEqual(after[2].status, "missing_data")
        self.assertIsNone(after[3].atr14)
        self.assertEqual(after[3].prior_bars, ())

    def test_naive_minute_not_silently_coerced_and_price_bases_cannot_mix(self):
        day = date(2026, 12, 18)
        series = list(rows(day))
        series[0][3] = "2026-12-18T09:30:00"
        [d] = list(self.open(series).sessions(day, day))
        self.assertEqual((d.status, d.invalid_rows), ("invalid_data", 1))
        series[0][2] = "raw"
        with self.assertRaisesRegex(ValueError, "mixes price bases"):
            self.open(series)
