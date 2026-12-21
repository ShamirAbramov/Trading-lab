import unittest
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from tradinglab.event_radar.tase_opening import IndexMembers, OpeningSnapshot, scan_opening

IL = ZoneInfo('Asia/Jerusalem')
UTC = timezone.utc


class OpeningScannerTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 21, 10, 5, 15, tzinfo=IL)
        self.day = self.now.date()
        self.prior_known = self.now - timedelta(days=1)
        self.ta125 = IndexMembers('TA-125', self.day, self.prior_known, frozenset({'AA', 'AB'}))
        self.sme = IndexMembers('TA-SME60', self.day, self.prior_known, frozenset({'AB', 'BC'}))
        self.snap = OpeningSnapshot(
            'AB', 'AB.TA', 104., 100., self.now.replace(minute=0, second=0),
            self.now.replace(second=1), 450_000, 150_000, 12, self.prior_known,
            verified_price_basis=True)

    def scan(self, rows=None, **kw):
        params = dict(now=self.now, verified_trading_session=self.day, memberships=[self.ta125, self.sme],
                      snapshots=[self.snap] if rows is None else rows)
        params.update(kw)
        return scan_opening(**params)

    def test_union_no_duplicates_and_watch_only_timestamps(self):
        r = self.scan([self.snap, self.snap])
        self.assertEqual((r.state, r.expected, r.evaluable), ('partial', 3, 1))
        self.assertEqual(r.rejected, {'missing_snapshot': 2})
        self.assertEqual(len(r.watches), 1)
        w = r.watches[0]
        self.assertEqual((w.indices, w.gap_pct, w.turnover_multiple), (('TA-125','TA-SME60'), 4, 3))
        self.assertEqual((w.status, w.kind), ('WATCH_ONLY', 'TASE_OPENING_GAP'))
        self.assertEqual(w.event_time, datetime(2026, 12, 21, 8, tzinfo=UTC))
        self.assertEqual(w.detection_time, self.now.astimezone(UTC))
        self.assertLess(w.snapshot_time, w.detection_time)
        self.assertFalse({'order','side','shares','entry_price'} & asdict(w).keys())
        with self.assertRaises(ValueError):
            replace(w, status='BUY')

    def test_wire_contract_matches_both_event_types(self):
        from tradinglab.event_radar import watch_payload
        from tradinglab.event_radar.maya import normalize_maya
        opening = self.scan().watches[0]
        maya = normalize_maya(
            dict(report_id="art123", symbol="AB.TA", title="Contract",
                 published_at="2026-12-21T09:04:00+02:00", category="contract",
                 source_url="https://maya.tase.co.il/company/123"),
            detection_time=self.now)
        for e in (opening, maya):
            p = watch_payload(e)
            self.assertEqual(p["status"], "WATCH_ONLY")
            self.assertTrue(p["detection_time"].endswith("+00:00"))
            self.assertIn("event_time", p)
            self.assertFalse({"order", "entry_price", "disposition"} & p.keys())
        with self.assertRaises(TypeError):
            watch_payload({"status": "BUY"})

    def test_strict_gap_and_minimum_unusual_turnover(self):
        for price in (103., 102.9999):
            with self.subTest(price=price):
                self.assertIn('gap_not_above_threshold', self.scan([replace(self.snap, opening_price=price)]).rejected)
        self.assertFalse(self.scan([replace(self.snap, turnover_ils=299_999)]).watches)
        self.assertTrue(self.scan([replace(self.snap, turnover_ils=300_000)]).watches)

    def test_after_1015_groups_and_delayed_open_do_not_use_indicative_open(self):
        later = self.now.replace(minute=15)
        self.assertIn('not_open_at_detection', self.scan([replace(self.snap, open_at=later)]).rejected)
        self.assertIn('not_open_at_detection', self.scan([replace(self.snap, confirmed_open=False)]).rejected)

    def test_no_calendar_no_scan_and_exact_local_window(self):
        self.assertEqual(self.scan(verified_trading_session=None).state, 'session_not_verified')
        self.assertEqual(self.scan(now=self.now+timedelta(minutes=1)).state, 'outside_1005_window')
        self.assertEqual(self.scan(now=self.now-timedelta(minutes=1)).state, 'outside_1005_window')
        self.assertTrue(self.scan(now=self.now.astimezone(UTC)).watches)
        with self.assertRaises(ValueError):
            self.scan(now=self.now.replace(tzinfo=None))

    def test_fail_closed_old_price_basis_and_future_baseline(self):
        for row, reason in (
            (replace(self.snap, captured_at=self.now-timedelta(seconds=40)), 'unverified_or_stale_snapshot'),
            (replace(self.snap, captured_at=self.now+timedelta(seconds=1)), 'unverified_or_stale_snapshot'),
            (replace(self.snap, verified_price_basis=False), 'invalid_price_basis'),
            (replace(self.snap, historical_baseline_available_at=self.now), 'missing_comparable_turnover_baseline'),
            (replace(self.snap, historical_session_count=4), 'missing_comparable_turnover_baseline'),
            (replace(self.snap, turnover_ils=float('nan')), 'invalid_turnover'),
        ):
            with self.subTest(reason=reason):
                self.assertIn(reason, self.scan([row]).rejected)

    def test_missing_membership_no_claim_of_zero_signals(self):
        self.assertEqual(self.scan(memberships=[self.ta125]).state, 'missing_index_membership')
        bad = replace(self.sme, available_at=self.now)
        self.assertEqual(self.scan(memberships=[self.ta125, bad]).state, 'invalid_index_membership')
        bad = replace(self.sme, effective_session=self.prior_known.date())
        self.assertEqual(self.scan(memberships=[self.ta125, bad]).state, 'invalid_index_membership')

    def test_contradictory_snapshots_and_outside_index_not_emitted(self):
        r = self.scan([self.snap, replace(self.snap, opening_price=106), replace(self.snap, security_id='ZZ')])
        self.assertFalse(r.watches)
        self.assertIn('conflicting_snapshot', r.rejected)
