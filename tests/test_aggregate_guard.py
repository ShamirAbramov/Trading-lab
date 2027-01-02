"""Issue #47: the aggregate guard across all core paper books (owner Shamir, 2027-01-01).

Every guard must fire exactly at its threshold, block entries only (never exits), release only
by its own rule, and no single book may bypass the shared budget.
"""
import os
import tempfile
import unittest

from tradinglab.aggregate_guard import AggregateGuard, AggressiveConfig, GuardConfig, iso_week

D1 = "2027-01-04"          # Monday
D2 = "2027-01-05"
W1 = iso_week(D1)
M1 = "2027-01"


def fed_guard(books=("robot", "mix"), equity=20000.0, day=D1):
    g = AggregateGuard()
    g.record_snapshot({b: equity for b in books}, day, week=iso_week(day), month=day[:7])
    return g


def entry(g, **kw):
    kw.setdefault("day", D1)
    kw.setdefault("risk_ils", 100.0)
    kw.setdefault("book_equity_ils", 20000.0)
    kw.setdefault("position_ils_after", 3000.0)
    kw.setdefault("data_fresh", True)
    return g.check_entry(**kw)


def set_all(g, day, each):
    """Move every book to `each` on `day`, latching the new day/week period starts at the
    aggregate as it was BEFORE the move (one unchanged snapshot first), like books that
    report their opening equity before they trade."""
    g.record_snapshot(dict(g.books), day, week=iso_week(day), month=day[:7])
    g.record_snapshot({b: each for b in g.books}, day, week=iso_week(day), month=day[:7])


class AggregateGuardTest(unittest.TestCase):
    def test_shared_budget_across_books(self):
        g = fed_guard()
        self.assertEqual(g.aggregate_equity(), 40000.0)
        # 1% of the SHARED base, not 1% per book: ₪400 total, whichever book asks
        self.assertEqual(g.max_risk_ils(), 400.0)
        ok, _ = entry(g, risk_ils=400.0)
        self.assertTrue(ok)
        ok, reason = entry(g, risk_ils=400.01)
        self.assertFalse(ok)
        self.assertEqual(reason, "risk_cap")

    def test_daily_stop_fires_exactly_at_minus_2_percent(self):
        g = fed_guard()
        g.record_equity("robot", 20000 * 0.981, D1, week=W1, month=M1)   # aggregate -0.95%: open
        ok, _ = entry(g)
        self.assertTrue(ok)
        g.record_equity("mix", 20000 * 0.96, D1, week=W1, month=M1)      # aggregate -2.95%: stopped
        ok, reason = entry(g)
        self.assertFalse(ok)
        self.assertEqual(reason, "daily_stop")
        self.assertEqual(g.check_exit(), (True, None))                   # exits never blocked

    def test_daily_stop_releases_next_day(self):
        g = fed_guard()
        set_all(g, D1, 19600.0)                                           # -2% day: stopped
        ok, _ = entry(g)
        self.assertFalse(ok)
        set_all(g, D2, 19600.0)                                           # new day, flat: week/month at -2%
        ok, _ = entry(g, day=D2)
        self.assertTrue(ok)

    def test_weekly_stop_fires_at_minus_3_percent(self):
        g = fed_guard()
        set_all(g, "2027-01-05", 19700.0)                                 # day -1.5%
        set_all(g, "2027-01-06", 19350.0)                                 # day -1.8%, week -3.25%
        ok, reason = entry(g, day="2027-01-06")
        self.assertFalse(ok)
        self.assertEqual(reason, "weekly_stop")

    def test_monthly_stop_fires_at_minus_5_percent(self):
        g = fed_guard()
        set_all(g, "2027-01-05", 19600.0)
        set_all(g, "2027-01-11", 19200.0)                                 # new ISO week latches at 39,200
        set_all(g, "2027-01-18", 19000.0)                                 # day/week about -1%, month -5%
        ok, reason = entry(g, day="2027-01-18")
        self.assertFalse(ok)
        self.assertEqual(reason, "monthly_stop")

    def test_ladder_halves_risk_at_minus_3_from_peak(self):
        g = fed_guard()
        self.assertEqual(g.risk_scale(), 1.0)
        g.record_equity("robot", 19400.0, D1, week=W1, month=M1)
        g.record_equity("mix", 19400.0, D1, week=W1, month=M1)           # -3% from the 40,000 peak
        self.assertEqual(g.risk_scale(), 0.5)
        self.assertEqual(g.max_risk_ils(), 0.01 * 0.5 * 38800.0)

    def test_ladder_sends_aggressive_sleeves_to_tracking_at_minus_5(self):
        # peak 44,000 built in January; the drop lands on 30 Jan and 1 Feb is flat at the
        # dropped level, so every period start latches there and only the LADDER can fire
        g = fed_guard()
        set_all(g, "2027-01-29", 22000.0)                                 # peak 44,000
        set_all(g, "2027-01-30", 20900.0)                                 # -5.0% from the peak
        set_all(g, "2027-02-01", 20900.0)                                 # flat: period starts latch here
        self.assertEqual(g.drawdown(), 0.05)
        ok, reason = entry(g, day="2027-02-01", aggressive=True, aggressive_exposure_after_ils=1000.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "aggressive_off")
        ok, _ = entry(g, day="2027-02-01")                                # the ladder alone must
        self.assertTrue(ok)                                               # not block core entries
        g2 = fed_guard()
        set_all(g2, "2027-01-29", 22000.0)
        set_all(g2, "2027-01-30", 21120.0)                                # -4.0% from peak: tier 1 only
        set_all(g2, "2027-02-01", 21120.0)
        ok, _ = entry(g2, day="2027-02-01", aggressive=True, aggressive_exposure_after_ils=1000.0)
        self.assertTrue(ok)

    def test_lock_at_minus_10_until_owner_resume(self):
        g = fed_guard()
        g.record_equity("robot", 18000.0, D1, week=W1, month=M1)
        g.record_equity("mix", 18000.0, D1, week=W1, month=M1)           # -10% from peak
        self.assertTrue(g.locked)
        ok, reason = entry(g)
        self.assertFalse(ok)
        self.assertEqual(reason, "locked")
        g.record_equity("robot", 20000.0, D2, week=W1, month=M1)         # recovery does NOT unlock
        g.record_equity("mix", 20000.0, D2, week=W1, month=M1)
        ok, _ = entry(g, day=D2)
        self.assertFalse(ok)
        g.resume()                                                        # only the owner resume unlocks
        ok, _ = entry(g, day=D2)
        self.assertTrue(ok)

    def test_caps_position_and_aggressive_sleeve(self):
        g = fed_guard()
        ok, reason = entry(g, position_ils_after=5000.01)                 # > 25% of the book's ₪20,000
        self.assertFalse(ok)
        self.assertEqual(reason, "position_cap")
        ok, reason = entry(g, aggressive=True, aggressive_exposure_after_ils=8000.01)  # > 20% of ₪40,000
        self.assertFalse(ok)
        self.assertEqual(reason, "sleeve_cap")
        ok, _ = entry(g, aggressive=True, aggressive_exposure_after_ils=8000.0)
        self.assertTrue(ok)

    def test_no_averaging_down_and_no_stale_data(self):
        g = fed_guard()
        ok, reason = entry(g, averaging_down=True)
        self.assertFalse(ok)
        self.assertEqual(reason, "averaging_down")
        ok, reason = entry(g, data_fresh=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "stale_data")

    def test_kill_switch_blocks_entries_not_exits(self):
        home = tempfile.mkdtemp()
        kill = os.path.join(home, "KILL_SWITCH")
        open(kill, "w").write("x")
        g = AggregateGuard(kill_switch=kill)
        g.record_equity("robot", 20000.0, D1, week=W1, month=M1)
        ok, reason = entry(g)
        self.assertFalse(ok)
        self.assertEqual(reason, "kill_switch")
        self.assertEqual(g.check_exit(), (True, None))

    def test_profit_sweep_after_a_plus_5_month(self):
        g = fed_guard()
        set_all(g, "2027-01-31", 21200.0)                                 # January closes at 42,400
        set_all(g, "2027-02-01", 21200.0)                                 # month rolls: sweep happens
        # January returned 42,400/40,000 = +6%: half the ₪2,400 profit is protected
        self.assertEqual(g.protected_cash_ils, 1200.0)
        self.assertEqual(g.risk_base(), 42400.0 - 1200.0)

    def test_no_sweep_after_a_small_month(self):
        g = fed_guard()
        set_all(g, "2027-01-31", 20400.0)
        set_all(g, "2027-02-01", 20400.0)
        self.assertEqual(g.protected_cash_ils, 0.0)                       # +2% month: nothing swept

    def test_entries_before_effective_date_untouched(self):
        g = AggregateGuard()
        g.record_equity("robot", 20000.0, "2026-12-31", week=iso_week("2026-12-31"), month="2026-12")
        ok, reason = entry(g, day="2026-12-31")
        self.assertFalse(ok)
        self.assertEqual(reason, "before_effective")

    def test_state_roundtrip(self):
        g = fed_guard()
        g2 = AggregateGuard.from_dict(g.to_dict())
        self.assertEqual(g2.aggregate_equity(), 40000.0)
        self.assertEqual(g2.peak_ils, 40000.0)


class AggressiveGuardTest(unittest.TestCase):
    """The chase book's own guard: isolated from the core, only its own -40% lock."""

    def test_core_lock_does_not_touch_aggressive_guard(self):
        core = fed_guard()
        core.record_equity("robot", 18000.0, D1, week=W1, month=M1)
        core.record_equity("mix", 18000.0, D1, week=W1, month=M1)
        self.assertTrue(core.locked)
        ag = AggregateGuard(cfg=AggressiveConfig())
        ag.record_equity("aggressive", 20000.0, D1, month=M1)
        ag.record_equity("aggressive", 18000.0, D1, month=M1)             # -10%: nothing happens here
        self.assertFalse(ag.locked)
        ok, _ = ag.entries_allowed(day=D1, aggressive=True, data_fresh=True)
        self.assertTrue(ok)

    def test_aggressive_lock_at_minus_40_only(self):
        ag = AggregateGuard(cfg=AggressiveConfig())
        ag.record_equity("aggressive", 20000.0, D1, month=M1)
        ag.record_equity("aggressive", 12100.0, D2, month=M1)             # -39.5%: still open
        self.assertFalse(ag.locked)
        ag.record_equity("aggressive", 12000.0, D2, month=M1)             # -40%: locked
        self.assertTrue(ag.locked)
        ok, reason = ag.entries_allowed(day=D2, aggressive=True, data_fresh=True)
        self.assertFalse(ok)
        self.assertEqual(reason, "locked")
        self.assertEqual(ag.check_exit(), (True, None))


if __name__ == "__main__":
    unittest.main()
