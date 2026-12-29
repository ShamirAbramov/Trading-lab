import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import radar, tracking
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar

D = date(2026, 12, 3)


def bars(n, start=100.0, step=0.1, vol=50000):
    o = cal.session(D)[0]
    out, p = [], start
    for i in range(n):
        out.append(Bar(o + timedelta(minutes=5 * i), p, p + 0.3, p - 0.2, p + step, vol))
        p += step
    return out


class RadarTest(unittest.TestCase):
    def setUp(self):
        self.lv = radar.arm_levels(bars(12), prev_close=98.0, avg_daily_volume=2e6)

    def test_watch_to_a_is_recorded_once_at_same_level(self):
        day = "2026-12-23"
        b = dict(symbol="XYZ", level=10.123, grade="B", time=day + "T14:45:00+00:00")
        a = dict(b, grade="A", time=day + "T15:00:00+00:00")
        later_b = dict(b, time=day + "T15:01:00+00:00")
        self.assertEqual(radar.new_events([a, a, later_b], [b], day), [a])
        self.assertEqual(radar.new_events([a, later_b], [a, b], day), [])
        self.assertEqual(radar.new_events([b, a, a], [], day), [b, a])
        self.assertEqual(radar.new_events([a], [dict(a, time="2026-12-22T15:00:00+00:00")], day), [a])
        self.assertEqual(radar.new_events([later_b], [b], day), [])

    def test_arm(self):
        self.assertAlmostEqual(self.lv["hod"], max(b.high for b in bars(12)), places=6)
        self.assertIsNotNone(self.lv["vwap"])
        self.assertIsNone(radar.arm_levels(bars(2), 98, 1e6))

    def test_breakout_detected_with_volume(self):
        q = dict(price=self.lv["hod"] * 1.004, day_volume=1.5e6)          # 60 min in: expected ~0.255*2M
        e = radar.check("AAA", self.lv, q, 60)
        self.assertIsNotNone(e)
        self.assertGreater(e["rvol"], 1.5)
        self.assertLess(e["stop"], e["price"])
        self.assertAlmostEqual(e["target"] - e["price"], 2 * (e["price"] - e["stop"]), places=3)
        self.assertLessEqual(e["risk_pct"], 6.0)
        self.assertIn("יוצאים בהפסד", radar.alert_text(e))

    def test_no_breakout_cases(self):
        hod = self.lv["hod"]
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 0.999, day_volume=3e6), 60))   # not above HOD
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 1.004, day_volume=2e5), 60))   # thin volume
        self.assertIsNone(radar.check("AAA", self.lv, dict(price=hod * 1.004, day_volume=3e6), 10))   # too early
        flat = dict(self.lv, prev_close=hod)                                                          # not up 2%
        self.assertIsNone(radar.check("AAA", flat, dict(price=hod * 1.004, day_volume=3e6), 60))

    def test_no_volume_variant(self):
        hod = self.lv["hod"]
        q = dict(price=hod * 1.004, day_volume=2e5)                        # thin: the real radar says no
        self.assertIsNone(radar.check("AAA", self.lv, q, 60))
        e = radar.check("AAA", self.lv, q, 60, min_rvol=0)
        self.assertIsNotNone(e)
        e.update(grade="N", time="2026-12-14T15:00:00+00:00")
        o = radar.as_opportunity(e, e["time"])
        self.assertEqual(o["strategy"], "radar_nv")
        recs = [dict(o, status="closed", ret_final=1.0), dict(o, strategy="radar_a", status="closed", ret_final=-0.5)]
        self.assertEqual(radar.book(recs, "2026-12-14", "2026-12-14")["trades"], 1)       # A only
        self.assertEqual(radar.book(recs, "2026-12-14", "2026-12-14", strategies=("radar_a", "radar_nv"))["trades"], 2)

    def test_tracked_same_day(self):
        home = tempfile.mkdtemp()
        b = bars(30)
        e = radar.check("AAA", self.lv, dict(price=self.lv["hod"] * 1.004, day_volume=1.5e6), 60)
        t = b[11].time + timedelta(minutes=3)
        # The live alert must actually have been recorded before the modeled entry.
        tracking.record(home, "radar", [radar.as_opportunity(e, t.isoformat())], t)
        tracking.update(home, "radar", {"AAA": type("S", (), {"bars": b})()}, datetime(2026, 12, 3, 18, tzinfo=timezone.utc))
        r = tracking.load(home, "radar")[0]
        self.assertEqual(r["entry_time"], b[12].time.isoformat())
        self.assertEqual(r["entry"], round(b[12].open, 4))
        self.assertEqual(r["entry_basis"], "post_seen_5m_open_v2")
        self.assertIn(r["status"], ("open", "closed"))

    def test_late_radar_publication_never_backfills_earlier_entry(self):
        home = tempfile.mkdtemp()
        b = bars(30)
        e = radar.check("AAA", self.lv, dict(price=self.lv["hod"] * 1.004, day_volume=1.5e6), 60)
        t = b[11].time + timedelta(minutes=3)
        observed = datetime(2026, 12, 3, 18, tzinfo=timezone.utc)
        tracking.record(home, "radar", [radar.as_opportunity(e, t.isoformat())], observed)
        tracking.update(home, "radar", {"AAA": type("S", (), {"bars": b})()}, observed)
        r = tracking.load(home, "radar")[0]
        self.assertNotIn("entry_time", r)
        self.assertEqual(r["status"], "waiting")
        self.assertEqual(r["entry_basis"], "unresolved")

    def test_volume_curve(self):
        self.assertAlmostEqual(radar.expected_volume_fraction(0), 0.12)
        self.assertEqual(radar.expected_volume_fraction(400), 1.0)




class RadarBookTest(unittest.TestCase):
    def test_book_counts_a_grade_only_and_no_trade_days(self):
        recs = [dict(strategy="radar_a", signal_time="2026-12-07T15:10:00+00:00", ref_price=100.0, stop=99.0,
                     status="closed", ret_final=2.0),                       # +2R -> +200
                dict(strategy="radar_a", signal_time="2026-12-07T16:10:00+00:00", ref_price=50.0, stop=49.5,
                     status="closed", ret_final=-1.25),                     # -1.25R -> -125
                dict(strategy="radar_b", signal_time="2026-12-08T15:10:00+00:00", ref_price=10.0, stop=9.9,
                     status="closed", ret_final=5.0),                       # B grade: not taken
                dict(strategy="radar_a", signal_time="2026-12-09T15:10:00+00:00", ref_price=10.0, stop=9.9,
                     status="open")]
        b = radar.book(recs, "2026-12-07", "2026-12-09")
        self.assertEqual(b["days"], 3)
        self.assertEqual(b["days_traded"], 1)
        self.assertEqual(b["days_no_trade"], 2)
        self.assertEqual(b["total_ils"], round(0.75 * radar.RISK_ILS))
        self.assertEqual(b["win_rate_pct"], 50.0)
        self.assertEqual(b["recent"][0]["open"], 1)

    def test_grade(self):
        lv = radar.arm_levels(bars(12), prev_close=95.0, avg_daily_volume=1e6)
        q = dict(price=lv["hod"] * 1.004, day_volume=2e6)
        self.assertEqual(radar.check("AAA", lv, q, 60, day_on=True)["grade"], "A")
        self.assertEqual(radar.check("AAA", lv, q, 60, day_on=True)["grade"], "A")
        self.assertEqual(radar.check("AAA", lv, q, 60, day_on=False)["grade"], "B")     # last one failed: watch only
        self.assertEqual(radar.check("AAA", lv, q, 60, day_on=None)["grade"], "B")      # first of the day
        self.assertEqual(radar.check("AAA", lv, q, 150, day_on=True)["grade"], "B")     # after the first two hours

    def test_day_on_uses_only_closed_before_now(self):
        recs = [dict(signal_time="2026-12-07T15:00:00+00:00", status="closed", ret_final=-1.0, exit_time="2026-12-07T15:20:00+00:00"),
                dict(signal_time="2026-12-07T15:05:00+00:00", status="closed", ret_final=2.0, exit_time="2026-12-07T15:40:00+00:00"),
                dict(signal_time="2026-12-06T15:05:00+00:00", status="closed", ret_final=2.0, exit_time="2026-12-06T15:40:00+00:00")]
        self.assertIsNone(radar.day_on(recs, "2026-12-07", "2026-12-07T15:10:00+00:00"))
        self.assertFalse(radar.day_on(recs, "2026-12-07", "2026-12-07T15:30:00+00:00"))
        self.assertTrue(radar.day_on(recs, "2026-12-07", "2026-12-07T15:45:00+00:00"))
        recs.append(dict(signal_time="2026-12-07T15:30:00+00:00", status="closed", ret_final=-1.5, exit_time="2026-12-07T16:00:00+00:00"))
        self.assertTrue(radar.day_on(recs, "2026-12-07", "2026-12-07T16:05:00+00:00"))   # one winner today is enough


class SizeTest(unittest.TestCase):
    def test_size_by_risk_and_cap(self):
        z = radar.size(100.0, 98.0, 3.5, risk_ils=100, max_pos_ils=5000)   # 7 ILS risk/share -> 14 shares
        self.assertEqual(z["shares"], 14)
        self.assertLessEqual(z["risk_ils"], 100)
        w = radar.size(100.0, 99.9, 3.5, risk_ils=100, max_pos_ils=5000)   # tiny stop -> capped by position
        self.assertEqual(w["shares"], 14)
        self.assertLessEqual(w["cost_ils"], 5000)
        live = radar.size(100.0, 97.0, 3.5)                                 # live: 500 ILS risk, 20,000 cap
        self.assertLessEqual(live["risk_ils"], radar.RISK_ILS)
        self.assertLessEqual(live["cost_ils"], radar.MAX_POSITION_ILS)
        self.assertEqual(radar.size(100, 101, 3.5)["shares"], 0)


class AlertQualityTest(unittest.TestCase):
    def test_exit_alert_in_shekels(self):
        from tradinglab import radar
        t, b = radar.exit_alert(dict(symbol="XYZ", outcome="target", ref_price=10.0, stop=9.5, exit=11.0, ret_final=9.75,
                                     risk_ils=100))
        self.assertIn("הגיעה ליעד", t)
        self.assertIn("+₪195", t)
        t, b = radar.exit_alert(dict(symbol="XYZ", outcome="stop", ref_price=10.0, stop=9.5, exit=9.5, ret_final=-5.25,
                                     risk_ils=100))
        self.assertIn("-₪105", t)

    def test_quote_timing_does_not_pass_missing_or_stale_data_as_current(self):
        from datetime import datetime, timedelta, timezone
        now = datetime(2026, 12, 21, 16, tzinfo=timezone.utc)
        self.assertEqual(radar.observation_timing({}, now)["quote_freshness"], "unknown")
        self.assertEqual(radar.observation_timing({"time": now + timedelta(seconds=1)}, now)["quote_freshness"], "invalid")
        old = radar.observation_timing({"time": now - timedelta(seconds=95)}, now)
        self.assertEqual((old["quote_age_seconds"], old["quote_freshness"]), (95, "stale"))
        self.assertEqual(radar.observation_timing({"time": now}, now)["quote_freshness"], "fresh")

    def test_declined_breakout_is_not_a_buy(self):
        e = dict(symbol="DOGZ", price=.81, shares=2439, stop=.76, target=.90)
        t, b = radar.entry_notice(e, dict(ok=False, reason="ניו יורק במעקב בלבד"))
        self.assertIn("למעקב בלבד", t)
        self.assertIn("לא נפתחה עסקה", b)
        self.assertIn("$0.81", b)
        for stale in ("קונים", "2439", "2,439", "0.90", "מוכרים"):
            self.assertNotIn(stale, t + b)

    def test_accepted_result_describes_paper_fill_not_candidate_size(self):
        t, b = radar.entry_notice(dict(symbol="XYZ", price=10, shares=100),
                                  dict(ok=True, order=dict(shares=32, price=10.02)))
        self.assertIn("עסקה מדומה", t)
        self.assertIn("32 מניות", b)
        self.assertIn("בלי כסף אמיתי", b)
        self.assertNotIn("100 מניות", b)

    def test_title_and_buttons(self):
        from tradinglab import radar
        e = dict(symbol="XYZ", price=12.4, shares=64)
        self.assertEqual(radar.alert_title(e), "👀 XYZ · למעקב בלבד")
        ex = radar.alert_extras("XYZ")
        self.assertTrue(ex["click"].endswith("#XYZ"))
        self.assertEqual(ex["actions"][0]["url"], ex["click"])


if __name__ == "__main__":
    unittest.main()
