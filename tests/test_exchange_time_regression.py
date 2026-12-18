from datetime import date, datetime, timedelta, timezone
from unittest import TestCase
from zoneinfo import ZoneInfo

import _path  # noqa: F401
from tradinglab.core import calendar as cal


class ExchangeCalendarRegression(TestCase):
    def test_repeated_hour_round_trips(self):
        ny = ZoneInfo("America/New_York")
        first = datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc)
        for hour in (0, 1, 2):
            utc = first + timedelta(hours=hour)
            ours = utc.astimezone(cal.ET)
            golden = utc.astimezone(ny)
            with self.subTest(utc=utc):
                self.assertEqual(ours.isoformat(), golden.isoformat())
                self.assertEqual(ours.fold, golden.fold)
                self.assertEqual(ours.astimezone(timezone.utc), utc)

    def test_spring_gap_fold_offsets_match_iana(self):
        for fold in (0, 1):
            local = datetime(2026, 3, 8, 2, 30, fold=fold)
            self.assertEqual(local.replace(tzinfo=cal.ET).utcoffset(),
                             local.replace(tzinfo=ZoneInfo('America/New_York')).utcoffset())

    def test_special_closure_from_exchange_memo_06_88(self):
        self.assertIsNone(cal.session(date(2007, 1, 2)))
        self.assertIsNotNone(cal.session(date(2007, 1, 3)))
