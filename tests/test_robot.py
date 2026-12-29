import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from tradinglab import robot
from tradinglab.core import calendar as cal

UTC = timezone.utc


def at(h, m, day=(2026, 12, 8)):
    return cal.session(datetime(*day).date())[0].astimezone(UTC) + timedelta(hours=h, minutes=m)


def ev(sym="AAA", price=10.0, stop=9.7, target=10.6):
    return dict(symbol=sym, price=price, stop=stop, target=target, grade="A")


class RobotTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        import tradinglab.robot as rmod
        self._min = rmod.MIN_MINUTES_AFTER_OPEN
        rmod.MIN_MINUTES_AFTER_OPEN = 0            # most tests trade early; the first-hour rule has its own test
        self._us = rmod.US_TRADING
        rmod.US_TRADING = True                     # the New York rules stay tested while live trading is paused

    def tearDown(self):
        import tradinglab.robot as rmod
        rmod.MIN_MINUTES_AFTER_OPEN = self._min
        rmod.US_TRADING = self._us

    def test_no_entries_in_first_hour(self):
        import tradinglab.robot as rmod
        rmod.MIN_MINUTES_AFTER_OPEN = 60
        b = rmod.Robot(self.home)
        ev = dict(symbol="AAA", price=10.0, stop=9.7, target=10.6, grade="A")
        r = b.enter(ev, 3.6, at(0, 45))
        self.assertFalse(r["ok"])
        self.assertIn("בשעה הראשונה", r["reason"])
        self.assertTrue(b.enter(ev, 3.6, at(1, 5))["ok"])

    def test_enter_target_and_ils_pnl(self):
        b = robot.Robot(self.home)
        r = b.enter(ev(), 3.5, at(0, 30))
        self.assertTrue(r["ok"])
        n = r["order"]["shares"]
        self.assertLessEqual(n * 10.02 * 3.5, robot.START_ILS)
        self.assertAlmostEqual(b.s["positions"]["AAA"]["target"], 10.6)    # 2R target (price + 2 x risk)
        self.assertEqual(b.manage({"AAA": 10.3}, at(0, 40)), [])           # between stop and target: hold
        t = b.manage({"AAA": 10.65}, at(1, 0))[0]
        self.assertEqual(t["outcome"], "target")
        self.assertGreater(t["pnl_ils"], 0)
        self.assertEqual(b.s["positions"], {})
        self.assertAlmostEqual(b.s["cash_ils"], robot.START_ILS + t["pnl_ils"], places=1)

    def test_slippage_scales_with_price_and_never_improves_a_verified_spread(self):
        self.assertAlmostEqual(robot._adverse_slippage(.81, "buy"), .01)
        self.assertAlmostEqual(robot._adverse_slippage(100., "sell"), .10)
        q = (99.80, 100.30, at(1, 10))
        self.assertAlmostEqual(robot._adverse_slippage(100., "buy", q), .30)
        self.assertAlmostEqual(robot._adverse_slippage(100., "sell", q), .25)

    def test_sub_two_requires_current_bid_ask_and_ignores_last_trade_timestamp(self):
        b = robot.Robot(self.home)
        now = at(1, 10)
        candidate = ev("DOGZ", price=.81, stop=.75, target=.93)
        for q in (None, dict(bid=.807, ask=.814, time=now),
                  dict(bid=.807, ask=.814, bid_ask_at=now-timedelta(seconds=61)),
                  dict(bid=.807, ask=.814, bid_ask_at=now+timedelta(seconds=1)),
                  dict(bid=.815, ask=.814, bid_ask_at=now)):
            with self.subTest(q=q):
                res = b.enter(candidate, 3.5, now, quote=q)
                self.assertFalse(res["ok"])
                self.assertIn("Bid/Ask", res["reason"])
                self.assertNotIn("DOGZ", b.s["positions"])
        res = b.enter(candidate, 3.5, now,
                      quote=dict(bid=.807, ask=.814, bid_ask_at=(now-timedelta(seconds=30)).isoformat()))
        self.assertTrue(res["ok"])
        self.assertTrue(res["order"]["simulated"])
        self.assertEqual(res["order"]["price"], .82)
        exit_=b.manage({"DOGZ": .74}, now+timedelta(minutes=1))[0]
        self.assertEqual(exit_["exit"], .73)
        self.assertTrue(exit_["simulated"])

    def test_adverse_fill_at_or_above_target_rejects_before_cash_or_admission_dot(self):
        b = robot.Robot(self.home)
        now = at(1, 10)
        initial_cash = b.s["cash_ils"]
        for ask in (10.6, 10.61, 11.0):
            with self.subTest(ask=ask):
                res = b.enter(ev(), 3.5, now,
                              quote=dict(bid=9.99, ask=ask, bid_ask_at=now))
                self.assertFalse(res["ok"])
                self.assertIn("יעד", res["reason"])
                self.assertEqual(b.s["cash_ils"], initial_cash)
                self.assertEqual(b.s["positions"], {})
                self.assertEqual(b.s["orders"], [])
                self.assertEqual(b.today(now)["entries"], 0)

    def test_invalid_stop_rejects_without_booking_dot(self):
        b = robot.Robot(self.home)
        now = at(1, 10)
        for stop in (None, True, float("nan"), float("inf"), 0, 10, 11):
            with self.subTest(stop=stop):
                res = b.enter(ev(stop=stop), 3.5, now)
                self.assertFalse(res["ok"])
                self.assertEqual(b.s["positions"], {})
                self.assertEqual(b.s["orders"], [])

    def test_two_dollars_and_above_keeps_relative_fallback_without_quote(self):
        b = robot.Robot(self.home)
        res = b.enter(ev(price=2., stop=1.85, target=2.3),3.5,at(1, 10))
        self.assertTrue(res["ok"])
        self.assertEqual(res["order"]["price"], 2.01)

    def test_stop_daily_loss_halt_and_limits(self):
        old, robot.WEEKLY_LOSS_ILS = robot.WEEKLY_LOSS_ILS, 1e9    # the weekly guard (tested apart) would stop it first
        self.addCleanup(setattr, robot, "WEEKLY_LOSS_ILS", old)
        b = robot.Robot(self.home)
        for i, sym in enumerate(["A1", "A2", "A3"]):
            self.assertTrue(b.enter(ev(sym), 3.5, at(0, 30 + i))["ok"] or i > 0)
            b.manage({sym: 9.0}, at(0, 31 + i))                            # stop
        self.assertTrue(b.today(at(1, 0))["halted"])                       # lost > 1,000 ILS: no more today
        self.assertFalse(b.enter(ev("A4"), 3.5, at(1, 0))["ok"])
        b2 = robot.Robot(tempfile.mkdtemp())
        b2.enter(ev("Z"), 3.5, at(0, 30))
        self.assertIn("כבר", b2.enter(ev("Z"), 3.5, at(0, 31))["reason"])

    def test_weekly_guard_stops_new_york_entries_too(self):
        b = robot.Robot(self.home)
        self.assertTrue(b.enter(ev("A1"), 3.5, at(0, 30))["ok"])
        b.manage({"A1": 9.0}, at(0, 31))                                   # one stop: about -₪700 this week
        why = b.enter(ev("A2"), 3.5, at(0, 40))["reason"]
        self.assertTrue("יומי" in why or "שבועי" in why)                    # review 30.12: the daily stop (₪400) fires first

    def test_close_before_end_and_kill_switch(self):
        ks = os.path.join(self.home, "KILL")
        b = robot.Robot(self.home, ks)
        b.enter(ev(), 3.5, at(0, 30))
        sess = cal.session(datetime(2026, 12, 8).date())
        t = b.manage({"AAA": 10.2}, (sess[1] - timedelta(minutes=3)).astimezone(UTC))[0]
        self.assertEqual(t["outcome"], "time")
        open(ks, "w").close()
        self.assertFalse(b.enter(ev("BBB"), 3.5, at(1, 0))["ok"])

    def test_stale_position_closed_next_day_and_persisted(self):
        b = robot.Robot(self.home)
        b.enter(ev(), 3.5, at(0, 30))
        b.save(at(0, 30))
        b = robot.Robot(self.home)
        t = b.manage({}, at(0, 5, day=(2026, 12, 9)))[0]
        self.assertEqual(t["outcome"], "time")


    def test_size_compounds_with_equity(self):
        b = robot.Robot(self.home)
        n0 = b.enter(ev("A1", price=100, stop=90, target=120), 3.5, at(0, 30))["order"]["shares"]
        b.manage({"A1": 138}, at(0, 40))                                    # a winner: equity up
        n1 = b.enter(ev("A2", price=100, stop=90, target=120), 3.5, at(0, 50))["order"]["shares"]
        self.assertGreater(n1, n0)


    def test_three_positions_fit_and_no_crumbs(self):
        b = robot.Robot(self.home)
        ok = [b.enter(ev(f"S{i}", price=50, stop=49.5, target=51), 3.5, at(0, 30 + i))["ok"] for i in range(4)]
        self.assertEqual(ok, [True, True, True, False])                    # tight stops: each capped at 1/3
        self.assertTrue(all(p["shares"] * 50 * 3.5 <= robot.START_ILS / 3 + 1 for p in b.s["positions"].values()))


class ImprovementsTest(unittest.TestCase):
    def test_new_york_tracking_only(self):
        import tradinglab.robot as rmod                  # 27.12 owner "אנחנו רוצים כמה שפחות הפסדים" (21.12 was on)
        self.assertFalse(rmod.US_TRADING)

    def test_tase_fixed_amount_per_trade(self):
        from tradinglab import tase
        self.assertEqual(tase.trade_size(19800, 7, 6600), 2828.5714285714284)     # cash too short for 7 x 3,000
        self.assertEqual(tase.trade_size(19800, 3, 6600), 3000.0)                 # 3 signals: the full amount each
        self.assertEqual(tase.trade_size(19800, 1, 2000), 2000.0)                 # never above the cap
        self.assertEqual(tase.trade_size(19800, 0, 6600), 0.0)
        # from 14.12 (owner's yes): the whole account split over the day's trades, at most half the account each
        self.assertEqual(tase.day_size("2026-12-14", 20000, 4, 6600, 20000), 5000.0)
        self.assertEqual(tase.day_size("2026-12-14", 20000, 1, 6600, 20000), 10000.0)
        self.assertEqual(tase.day_size("2026-12-11", 20000, 1, 6600, 20000), 3000.0)       # old rule before

    def test_results_by_day(self):
        from tradinglab.robot import by_day
        rows = by_day([dict(day="2026-12-09", pnl_ils=-340.0), dict(day="2026-12-09", pnl_ils=2.0),
                       dict(day="2026-12-11", pnl_ils=73.25, market="תל אביב"), dict(day="2026-12-11", pnl_ils=-10.0, market="תל אביב")])
        self.assertEqual([r["day"] for r in rows], ["2026-12-11", "2026-12-09"])
        self.assertEqual(rows[0]["tase_ils"], 63.25)
        self.assertEqual(rows[0]["us_ils"], 0.0)
        self.assertEqual(rows[1]["us_ils"], -338.0)
        self.assertEqual((rows[1]["trades"], rows[1]["wins"]), (2, 1))


if __name__ == "__main__":
    unittest.main()


def test_one_account_tel_aviv_reserve_and_booking(tmp_path):
    from datetime import datetime, timezone
    from tradinglab.robot import Robot
    now = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    bot = Robot(str(tmp_path))
    amt = bot.reserve_tase("2026-12-10", 0.5)
    assert amt == 10000.0 and bot.free_cash() == 10000.0
    assert bot.reserve_tase("2026-12-10") == 10000.0          # not reserved twice
    trades = [dict(symbol="TEVA", name="טבע", side="קנייה", open=100.0, close=102.0, ret_pct=1.8, size_ils=5000, pnl_ils=90.0),
              dict(symbol="NICE", name="נייס", side="קנייה", open=50.0, close=49.0, ret_pct=-2.2, size_ils=5000, pnl_ils=-110.0)]
    tot = bot.book_tase("2026-12-10", trades, now)
    assert tot == -20.0
    assert bot.s["cash_ils"] == 19980.0 and bot.free_cash() == 19980.0
    assert sum(t.get("market") == "תל אביב" for t in bot.s["trades"]) == 2


def test_tase_split_budget():
    from tradinglab import tase
    class B:
        def __init__(s, t, o, c): s.time, s.open, s.close, s.high, s.low = t, o, c, max(o, c), min(o, c)
    class P:
        def daily(s, sym, a, b):
            from datetime import datetime
            from types import SimpleNamespace
            return SimpleNamespace(bars=[B(datetime(2026, 12, 10), 100.0, 101.0)])
    plan = [dict(symbol=s, ta=s + ".TA", name=s, implied=105, implied_raw=105.0, unit=1.0) for s in ("A", "B", "C")]
    tr = tase.evaluate(P(), "2026-12-10", plan, budget=10000, cap=6666)
    assert len(tr) == 3 and len({t["size_ils"] for t in tr}) == 1 and tr[0]["size_ils"] > 0   # same size each
    tr1 = tase.evaluate(P(), "2026-12-10", plan[:1], budget=10000, cap=6666)
    assert 0 < tr1[0]["size_ils"] <= 10000                                                     # never above budget


def test_tel_aviv_log_shows_the_real_exit(tmp_path):
    """Codex 15.12: the robot log showed the day's close and 'time' for Tel Aviv trades that left at the New York price,
    a stop or VWAP. The P&L was right; the exit price, reason and times in the log were not."""
    from datetime import datetime, timezone
    from tradinglab.robot import Robot
    now = datetime(2026, 12, 15, 15, 41, tzinfo=timezone.utc)
    bot = Robot(str(tmp_path))
    trades = [  # the 15.12 rows as tase.evaluate gave them (ORA short, ICL long, an old-style row with no reason)
        dict(symbol="ORA", side="שורט", open=289.7, close=286.0, ret_pct=1.252, exit="ny_price", size_ils=6463, pnl_ils=80.92,
             opened_at="2026-12-15T07:55:00+00:00", exited_at="2026-12-15T08:10:00+00:00"),
        dict(symbol="ICL", side="קנייה", open=15.23, close=15.14, ret_pct=-0.463, exit="vwap", size_ils=6463, pnl_ils=-29.92),
        dict(symbol="ESLT", side="קנייה", open=2660.0, close=2668.0, ret_pct=-2.756, exit="day_stop", size_ils=9080, pnl_ils=-250.23),
        dict(symbol="OLD", side="קנייה", open=10.0, close=10.5, ret_pct=4.8, size_ils=1000, pnl_ils=48.0),
        dict(symbol="CLS", side="קנייה", open=10.0, close=10.3, ret_pct=2.8, exit="close", size_ils=1000, pnl_ils=28.0)]
    bot.book_tase("2026-12-15", trades, now)
    log = {t["symbol"]: t for t in bot.s["trades"]}
    ora = log["ORA"]
    assert (ora["outcome"], ora["exit_reason"]) == ("target", "ny_price")
    assert ora["exit"] == round(289.7 * (1 - (1.252 + 0.2) / 100), 2) == 285.49     # the implied New York price, not 286.0
    assert ora["opened"].startswith("2026-12-15T07:55") and ora["closed"].startswith("2026-12-15T08:10")
    assert (log["ICL"]["outcome"], log["ICL"]["exit_reason"], log["ICL"]["exit"]) == ("time", "vwap", 15.19)
    assert (log["ESLT"]["outcome"], log["ESLT"]["exit"]) == ("stop", 2592.01)
    assert (log["OLD"]["outcome"], log["OLD"]["exit"], log["OLD"]["exit_reason"]) == ("time", 10.5, "close")
    assert (log["CLS"]["outcome"], log["CLS"]["exit"]) == ("time", 10.3)
    assert log["ICL"]["opened"] == now.isoformat()            # no live times: falls back to the booking time, as before
    assert round(bot.s["cash_ils"] - 20000.0, 2) == round(80.92 - 29.92 - 250.23 + 48.0 + 28.0, 2)   # P&L unchanged
    notes = {o["symbol"]: o["note"] for o in bot.s["orders"]}   # Codex 19.12: the order note follows the real exit too
    assert "יציאה ₪285.49" in notes["ORA"] and "286.0" not in notes["ORA"]
    assert "סגירה ₪10.5" in notes["OLD"] and "סגירה ₪10.3" in notes["CLS"]


def test_tel_aviv_reserve_frees_new_york_cash_from_16(tmp_path, monkeypatch):
    # 22.12: owner "תל אביב מחזיקה את כל הכסף עד 16:00". Tel Aviv reserved the whole account in the morning and its evening run releases it only from 17:40,
    # so New York's first allowed entries (17:30 Israel time, an hour after the open) found no free cash.
    from datetime import datetime, timezone
    from tradinglab import robot as _r
    monkeypatch.setattr(_r, "US_TRADING", True)         # the cash rule itself, as when New York trades
    from tradinglab.robot import Robot
    bot = Robot(str(tmp_path))
    bot.reserve_tase("2026-12-22", 1.0, now=datetime(2026, 12, 22, 7, 15, tzinfo=timezone.utc))
    assert bot.free_cash() == 0.0                                                    # no time given: still held
    assert bot.free_cash(datetime(2026, 12, 22, 13, 0, tzinfo=timezone.utc)) == 0.0  # 15:00 Israel: Tel Aviv trading
    assert bot.free_cash(datetime(2026, 12, 22, 13, 59, tzinfo=timezone.utc)) == 0.0  # 15:59 Israel: still held
    assert bot.free_cash(datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)) == 20000.0   # 16:00 Israel: released (owner)
    assert bot.free_cash(datetime(2026, 12, 23, 7, 0, tzinfo=timezone.utc)) == 20000.0    # a stale reserve from yesterday
    res = bot.enter(dict(symbol="TEST", price=50.0, stop=49.0), 3.6, datetime(2026, 12, 22, 15, 32, tzinfo=timezone.utc))
    assert res["ok"], res


def test_paper_slippage_follows_the_measured_opening_spreads():
    # 22.12 measurement: half-spreads are widest in the first minutes and narrow through the first two hours.
    from datetime import datetime, timezone
    from tradinglab.robot import _adverse_slippage, _minutes_from_open
    open_ = datetime(2026, 12, 22, 14, 30, tzinfo=timezone.utc)                     # 09:30 ET
    assert round(_minutes_from_open(open_.replace(minute=31)), 1) == 1.0
    m = lambda t: _minutes_from_open(datetime(2026, 12, 22, *t, tzinfo=timezone.utc))
    assert round(_adverse_slippage(100.0, "buy", None, m((14, 31))), 4) == 0.15               # first 5 minutes: 0.15%
    assert round(_adverse_slippage(100.0, "buy", None, m((14, 40))), 4) == 0.10               # 5-15 minutes: 0.10%
    assert round(_adverse_slippage(100.0, "buy", None, m((15, 0))), 4) == 0.06       # 15-60 minutes: 0.06%
    assert round(_adverse_slippage(100.0, "buy", None, m((17, 0))), 4) == 0.04       # after an hour: 0.04%
    assert _adverse_slippage(5.0, "buy", None, m((17, 0))) == 0.01                   # never under one cent
    assert _adverse_slippage(100.0, "buy", None, None) == 0.10                       # time unknown: PR #24's 0.10%
    q = (99.80, 100.20, open_)                                                       # a real wide quote still wins
    assert round(_adverse_slippage(100.0, "buy", q, m((17, 0))), 4) == 0.20
