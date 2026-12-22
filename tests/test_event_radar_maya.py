import unittest
from datetime import datetime, timezone

from tradinglab.event_radar.maya import fetch_maya_events, normalize_maya

SEEN = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)
ROW = {
    "report_id": "23509",
    "symbol": "ABC",
    "title": "חתימה על חוזה מהותי",
    "published_at": "2026-12-21T14:30:00+02:00",
    "category": "contract",
    "source_url": "https://maya.tase.co.il/reports/details/23509",
}


class MayaTests(unittest.TestCase):
    def test_utc_timestamps_and_watch_only(self):
        e = normalize_maya(ROW, detection_time=SEEN)
        self.assertEqual(e.event_time, datetime(2026, 12, 21, 12, 30, tzinfo=timezone.utc))
        self.assertEqual(e.detection_time, SEEN)
        self.assertEqual((e.event_id, e.symbol, e.source, e.market, e.disposition),
                         ("MAYA:23509", "ABC", "MAYA", "TASE", "WATCH_ONLY"))

    def test_fail_closed_on_bad_publications(self):
        for ts in (None, "", "2026-12-21", "2026-12-21T12:00:00", 179786, "2026-12-21T13:00:01Z",
                   "2026-12-21T20:99:00Z", "0000-12-21T12:00:00Z"):
            with self.subTest(ts=ts):
                self.assertIsNone(normalize_maya(dict(ROW, published_at=ts), detection_time=SEEN))

    def test_bad_detection_does_not_invoke_transport(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            fetch_maya_events(lambda: self.fail("transport must not run"),
                              detection_time=SEEN.replace(tzinfo=None))

    def test_material_filter_and_explicit_category_mapping(self):
        for category in ("contract", "order", "regulatory_approval", "guidance"):
            self.assertIsNotNone(normalize_maya(dict(ROW, category=category), detection_time=SEEN))
        for category in ("board_meeting", None, ["order"], "M01"):
            self.assertIsNone(normalize_maya(dict(ROW, category=category), detection_time=SEEN))
        self.assertEqual(normalize_maya(dict(ROW, category="M01"), detection_time=SEEN,
                                        category_map={"M01": "order"}).category, "order")

    def test_invalid_identity_or_untrusted_link(self):
        for changes in (dict(report_id=True), dict(symbol=""), dict(title=" "), dict(source_url=None),
                        dict(source_url="https://maya.tase.co.il@evil.invalid/reports/1"),
                        dict(source_url="https://maya.tase.co.il.evil.invalid/reports/1"),
                        dict(source_url="http://maya.tase.co.il/reports/1"),
                        dict(source_url="https://maya.tase.co.il:xyz/reports/1"),
                        dict(source_url="https://maya.tase.co.il:80/reports/1")):
            with self.subTest(changes=changes):
                self.assertIsNone(normalize_maya(dict(ROW, **changes), detection_time=SEEN))

    def test_injected_feed_deduplicates_and_keeps_reports_per_symbol(self):
        fetch_rows = lambda: [ROW, ROW, dict(ROW, symbol="XYZ"), dict(ROW, category="other")]
        events = fetch_maya_events(fetch_rows, detection_time=SEEN)
        self.assertEqual([e.symbol for e in events], ["ABC", "XYZ"])

    def test_provider_failure_is_not_an_empty_success(self):
        def bad_feed():
            raise RuntimeError("feed offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            fetch_maya_events(bad_feed, detection_time=SEEN)
