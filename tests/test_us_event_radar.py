import unittest
from datetime import datetime, timedelta, timezone

from tradinglab.us_event_radar import build_us_snapshot, fetch_news, normalize_news

SEEN = datetime(2026, 12, 21, 15, 1, tzinfo=timezone.utc)
ALPACA = {"news": [{"id": 21, "symbols": ["ACME", "ACME", "OTHER"], "headline": "Customer order announced",
                    "created_at": "2026-12-21T09:58:00-05:00", "updated_at": "2026-12-21T15:00:00Z"}]}
QUOTE = {"bid": "1.94", "ask": "1.945", "price": "1.94", "dollar_volume": "500000.01",
         "quote_time": "2026-12-21T15:00:30Z"}
URL = "https://www.sec.gov/Archives/edgar/data/0001234567/report.htm"


class NewsTests(unittest.TestCase):
    def test_alpaca_creation_not_update_and_dedup(self):
        rows = normalize_news("Alpaca", ALPACA, detection_time=SEEN)
        self.assertEqual([r.symbol for r in rows], ["ACME", "OTHER"])
        self.assertEqual(rows[0].event_time.isoformat(), "2026-12-21T14:58:00+00:00")
        self.assertEqual(rows[0].detection_time, SEEN)

    def test_revision_after_detection_cannot_backdate_current_headline(self):
        for revised in ("2026-12-21T15:05:00Z", "2026-12-21T15:00:00", "invalid"):
            payload = {"news": [dict(ALPACA["news"][0], updated_at=revised)]}
            self.assertEqual(normalize_news("ALPACA", payload, detection_time=SEEN), ())
        # A genuine later observation may use the later published revision.
        payload = {"news": [dict(ALPACA["news"][0], updated_at="2026-12-21T15:05:00Z")]}
        self.assertEqual(len(normalize_news("ALPACA", payload, detection_time=SEEN + timedelta(minutes=6))), 2)

    def test_finnhub_uses_integer_seconds_without_guessing_units(self):
        base = {"id": 1, "related": "ACME", "headline": "Guidance"}
        secs = int((SEEN - timedelta(minutes=3)).timestamp())
        self.assertEqual(len(normalize_news("Finnhub", [dict(base, datetime=secs)], detection_time=SEEN)), 1)
        for bad in (secs * 1000, str(secs), None, True):
            self.assertEqual(normalize_news("Finnhub", [dict(base, datetime=bad)], detection_time=SEEN), ())

    def test_feed_future_naive_or_missing_not_visible(self):
        for ts in (None, "2026-12-21", "2026-12-21T14:58:00", "2026-12-21T15:02:00Z"):
            payload = {"news": [dict(ALPACA["news"][0], created_at=ts)]}
            self.assertEqual(normalize_news("ALPACA", payload, detection_time=SEEN), ())

    def test_sec_atom_and_rss_require_explicit_cik_and_precise_time(self):
        atom = f"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
        <id>tag:sec.gov,123</id><title>8-K</title><updated>2026-12-21T09:58:00-05:00</updated>
        <link href="{URL}"/></entry></feed>"""
        rss = f"""<rss><channel><item><guid>x1</guid><title>8-K</title>
        <link>{URL}</link><pubDate>Mon, 21 Dec 2026 09:58:00 -0500</pubDate></item></channel></rss>"""
        for payload, basis in ((atom, "updated"), (rss, "pubDate")):
            rows = normalize_news("SEC", payload, detection_time=SEEN,
                                  sec_symbols=lambda cik: {"1234567": ["ACME"]}.get(cik, []))
            self.assertEqual((rows[0].symbol, rows[0].event_time_basis), ("ACME", basis))
            self.assertEqual(rows[0].event_time.isoformat(), "2026-12-21T14:58:00+00:00")
        self.assertEqual(normalize_news("SEC", rss, detection_time=SEEN, sec_symbols=lambda _: []), ())
        self.assertEqual(normalize_news("SEC", rss.replace(URL, "https://sec.gov.evil.invalid/h"),
                                        detection_time=SEEN, sec_symbols=lambda _: ["ACME"]), ())
        with self.assertRaises(ValueError):
            normalize_news("SEC", "<!DOCTYPE unsafe []><feed/>", detection_time=SEEN, sec_symbols=lambda _: [])

    def test_injected_unavailable_provider_is_not_empty_success(self):
        def bad():
            raise RuntimeError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            fetch_news("ALPACA", bad, detection_time=SEEN)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.news = normalize_news("ALPACA", ALPACA, detection_time=SEEN)[:1]

    def snapshot(self, q):
        return build_us_snapshot(self.news, {"ACME": q}, as_of=SEEN)

    def test_low_price_can_pass_with_reliable_narrow_quote(self):
        row, = self.snapshot(QUOTE)["active_watch"]
        self.assertEqual(row["disposition"], "WATCH_ONLY")
        self.assertEqual(row["quote_time"], "2026-12-21T15:00:30+00:00")
        self.assertFalse(row["eligibility"]["is_simulated_fill"])
        self.assertIsNone(row["eligibility"]["reject_reason"])

    def test_exact_and_failed_thresholds_and_missing_stale_distinct(self):
        cases = [
            ({"dollar_volume": "500000"}, "LOW_DOLLAR_VOLUME"),
            ({"bid": "99.75", "ask": "100.25"}, "WIDE_SPREAD"),
            ({"bid": "99.74", "ask": "100.26"}, "WIDE_SPREAD"),
            ({"ask": None}, "PRICE_BELOW_2_NO_QUOTE"),
            ({"ask": None, "price": "2"}, "MISSING_DATA"),
            ({"bid": "3", "ask": "2"}, "MISSING_DATA"),
            ({"dollar_volume": "NaN"}, "MISSING_DATA"),
            ({"quote_time": "2026-12-21T14:00:30Z"}, "STALE_DATA"),
            ({"quote_time": "2026-12-21T15:02:00Z"}, "STALE_DATA"),
            ({"quote_time": None}, "MISSING_DATA"),
        ]
        for changes, reason in cases:
            with self.subTest(changes=changes):
                snap = self.snapshot(dict(QUOTE, **changes))
                self.assertEqual(snap["active_watch"], [])
                blocked, = snap["blocked_watch"]
                self.assertEqual(blocked["disposition"], "WATCH_ONLY_BLOCKED")
                self.assertEqual(blocked["eligibility"]["reject_reason"], reason)
                self.assertFalse(blocked["eligibility"]["liquidity_passed"])
                self.assertFalse(blocked["eligibility"]["is_simulated_fill"])

    def test_event_first_seen_after_asof_excluded(self):
        s = build_us_snapshot(self.news, {"ACME": QUOTE}, as_of=SEEN - timedelta(minutes=1))
        self.assertEqual(s["active_watch"], [])
        self.assertEqual(s["blocked_watch"], [])
