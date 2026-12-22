import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from tradinglab import tase
from tradinglab.core.bars import Bar


class S:
    def __init__(self, bars):
        self.bars = bars


class FakeProv:
    """US at $10 flat, USD/ILS 3.5, Tel Aviv quoted in agorot (x100) -> ratio 100."""
    def __init__(self, day, ta_open, ta_close):
        self.day, self.o, self.c = day, ta_open, ta_close

    def daily(self, sym, start, end):
        base = datetime(2026, 1, 1, 21, tzinfo=timezone.utc)
        days = [base + timedelta(days=i) for i in range(60)]
        if sym == "ILS=X":
            return S([Bar(d, 3.5, 3.5, 3.5, 3.5, 0) for d in days])
        if sym.endswith(".TA"):
            bars = [Bar(d, 3500, 3500, 3500, 3500, 1000000) for d in days]
            if self.day is None:
                return S(bars)
            dd = datetime.combine(self.day, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=8)
            bars.append(Bar(dd, self.o, max(self.o, self.c), min(self.o, self.c), self.c, 1000000))
            return S(bars)
        last = datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc) - timedelta(hours=3)   # the day before `end`
        while days[-1] + timedelta(days=1) <= last:        # New York closes up to the plan day: the stale-close guard
            days.append(days[-1] + timedelta(days=1))
        return S([Bar(d, 10, 10, 10, 10, 1000) for d in days])


class TaseTest(unittest.TestCase):
    def test_plan_in_shekels_and_buy_below(self):
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 3, 2, 7, tzinfo=timezone.utc), 3.5)
        r = p[0]
        self.assertEqual(r["unit"], 100.0)
        self.assertAlmostEqual(r["implied"], 35.0, places=2)          # 10$ x 3.5 = 35 shekels
        self.assertAlmostEqual(r["buy_below"], 35 / 1.01, places=2)

    def test_evaluate_long_when_opens_below(self):
        from datetime import date
        d = date(2026, 3, 2)
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 3, 2, 7, tzinfo=timezone.utc), 3.5)[:1]
        tr = tase.evaluate(FakeProv(d, 3400, 3480), d.isoformat(), p)     # opened 2.9% below implied, rose
        self.assertEqual(tr[0]["side"], "קנייה")
        self.assertAlmostEqual(tr[0]["ret_pct"], 100 * (3480 / 3400 - 1) - tase.COST, places=2)
        self.assertEqual(tase.evaluate(FakeProv(d, 3495, 3400), d.isoformat(), p), [])   # inside the 1% band: no trade
        home = tempfile.mkdtemp()
        tase.save_plan(home, d.isoformat(), p, datetime.now(timezone.utc))
        tase.save_trades(home, d.isoformat(), tr, datetime.now(timezone.utc))
        from tradinglab.core.io import read_json
        import os
        self.assertEqual(read_json(os.path.join(home, "tase.json"))["summary"]["trades"], 1)


    def test_improved_rule_and_full_gap_exit_are_shadow_only(self):
        import json
        import os
        d = datetime(2026, 3, 3, tzinfo=timezone.utc).date()
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 3, 3, 7, tzinfo=timezone.utc), 3.5)[:1]
        tr = tase.evaluate(FakeProv(d, 3400, 3500), d.isoformat(), p)       # reached the New York price (3,500)
        t = tr[0]
        self.assertAlmostEqual(t["full_gap_pct"], 100 * (3500 / 3400 - 1) - tase.COST, places=2)
        self.assertAlmostEqual(t["ret_pct"], t["full_gap_pct"], places=2)   # same as the close here
        with tempfile.TemporaryDirectory() as h:
            with open(os.path.join(h, "ml_tase.json"), "w") as f:
                json.dump({"stocks": {t["symbol"]: {"n": 30, "avg_pct": -0.2}, "OK": {"n": 5, "avg_pct": -1},
                           "UP": {"n": 300, "avg_pct": -0.3, "recent_n": 60, "recent_avg_pct": 0.2},
                           "DOWN": {"n": 300, "avg_pct": 0.3, "recent_n": 60, "recent_avg_pct": -0.1}}}, f)
            self.assertEqual(tase.bad_stocks(h), {t["symbol"], "DOWN"})      # recent record wins; 5 signals: too few
            tase.save_trades(h, d.isoformat(), tr, datetime(2026, 3, 3, 16, tzinfo=timezone.utc))
            doc = json.load(open(os.path.join(h, "tase.json")))
            self.assertFalse(doc["days"][d.isoformat()]["trades"][0]["improved_ok"])
            self.assertEqual(doc["summary"]["improved_n"], 0)
            self.assertEqual(doc["summary"]["trades"], 1)                    # the real trade is still booked
        self.assertFalse(tase.improved_ok(dict(symbol="X", gap_diff=7.0), set()))   # gaps over 6%: skip

    def test_half_gap_exit_is_recorded_as_shadow_only(self):
        from datetime import date
        d = date(2026, 3, 2)

        class WithIntraday(FakeProv):
            def intraday(self, sym, interval, days):          # opens 3400, reaches 3450 (half way to 3500), ends 3420
                t0 = datetime(2026, 3, 2, 8, 0, tzinfo=timezone.utc)
                px = [3400, 3430, 3455, 3420]
                return S([Bar(t0 + timedelta(minutes=5 * i), p, p + 2, p - 2, p, 1000) for i, p in enumerate(px)])
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 3, 2, 7, tzinfo=timezone.utc), 3.5)[:1]
        tr = tase.evaluate(WithIntraday(d, 3400, 3420), d.isoformat(), p)
        self.assertAlmostEqual(tr[0]["ret_pct"], 100 * (3420 / 3400 - 1) - tase.COST, places=2)   # the real exit: close
        self.assertAlmostEqual(tr[0]["half_gap_pct"], 100 * (3450 / 3400 - 1) - tase.COST, places=2)
        home = tempfile.mkdtemp()
        tase.save_trades(home, d.isoformat(), tr, datetime.now(timezone.utc))
        from tradinglab.core.io import read_json
        import os
        sm = read_json(os.path.join(home, "tase.json"))["summary"]
        self.assertEqual(sm["half_gap_n"], 1)
        self.assertGreater(sm["half_gap_avg_pct"], sm["close_avg_pct"])


class VwapExitTest(unittest.TestCase):
    """Owner 14.12: get out early. From 15.12 a trade closes at the first 5-min close on the wrong side of VWAP."""
    t0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)

    def _run(self, day, t0):
        # implied 100 shekels vs open 97: a long. Price drifts up for 15 min, then closes under VWAP at bar 4.
        path = [(9700, 9720, 9690, 9710), (9710, 9740, 9700, 9730), (9730, 9760, 9720, 9750), (9750, 9760, 9740, 9745),
                (9745, 9745, 9600, 9610), (9610, 9615, 9500, 9510)]

        class P:
            def intraday(self, sym, i, d):
                return S([Bar(t0 + timedelta(minutes=5 * k), o, h, lo, c, 1000) for k, (o, h, lo, c) in enumerate(path)])
        plan = [dict(symbol="AAA", ta="AAA.TA", name="AAA", implied=100.0, implied_raw=10000.0, unit=100.0, vol20=2.0)]
        return tase.live_rows(P(), day, plan, budget=20000, cap=None, equity=20000)["AAA"]

    def test_exit_on_vwap_loss(self):
        a = self._run("2026-12-15", self.t0)
        self.assertEqual(a["exit_reason"], "vwap")
        self.assertAlmostEqual(a["ret_pct"], 100 * (9610 / 9700 - 1), places=2)

    def test_not_before_15_12(self):
        a = self._run("2026-12-14", self.t0 - timedelta(days=1))
        self.assertNotEqual(a["exit_reason"], "vwap")


def test_thin_stock_skipped():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace as S
    from tradinglab import tase
    from tradinglab.core.bars import Bar
    days = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(60)]

    class P:
        def daily(self, sym, a, b):
            if sym == "ILS=X":
                return S(bars=[Bar(d, 3.5, 3.5, 3.5, 3.5, 0) for d in days])
            if sym.endswith(".TA"):
                return S(bars=[Bar(d, 3500, 3500, 3500, 3500, 100) for d in days])   # ~₪3,500 a day: thin
            return S(bars=[Bar(d, 10, 10, 10, 10, 1000) for d in days])
    assert tase.plan(P(), days[-1], 3.5) == []


def test_live_rows_trigger_and_size():
    from datetime import datetime, timezone
    from types import SimpleNamespace as S
    from tradinglab import tase
    from tradinglab.core.bars import Bar
    t0 = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)      # 10:00 Israel

    class P:
        def intraday(self, sym, i, d):
            if sym == "AAA.TA":       # opens 3% under the New York price, then rises
                return S(bars=[Bar(t0, 9700, 9750, 9690, 9720, 1), Bar(t0.replace(minute=5), 9720, 9800, 9710, 9797, 1)])
            return S(bars=[Bar(t0, 10000, 10000, 10000, 10000, 1)])   # no gap
    plan = [dict(symbol="AAA", ta="AAA.TA", name="אאא", implied=100.0, implied_raw=10000.0, unit=100.0),
            dict(symbol="BBB", ta="BBB.TA", name="בבב", implied=100.0, implied_raw=10000.0, unit=100.0)]
    live = tase.live_rows(P(), "2026-12-10", plan, budget=10000, cap=6667)
    assert list(live) == ["AAA"]
    a = live["AAA"]
    assert a["side"] == "קנייה" and a["open"] == 97.0 and a["last"] == 97.97 and a["size_ils"] > 0
    assert abs(a["ret_pct"] - 1.0) < 0.01 and abs(a["pnl_ils"] - a["size_ils"] * a["ret_pct"] / 100) < 0.5


class ImprovedRuleLiveTest(unittest.TestCase):
    def test_from_14_12_the_robot_trades_the_improved_rule(self):
        from datetime import date
        d = date(2026, 12, 15)
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 12, 15, 7, tzinfo=timezone.utc), 3.5)[:2]
        tase.mark_bad(p, {p[1]["symbol"]})
        tr = tase.evaluate(FakeProv(d, 3400, 3450), d.isoformat(), p)        # high 3,450 < New York 3,500: out at the close
        self.assertEqual([t["symbol"] for t in tr], [p[0]["symbol"]])        # the bad-record stock is not traded
        self.assertEqual(tr[0]["exit"], "close")
        self.assertAlmostEqual(tr[0]["ret_pct"], tr[0]["close_pct"], places=3)
        tr = tase.evaluate(FakeProv(d, 3400, 3550), d.isoformat(), p[:1])     # reached 3,500: sold there, not at 3,550
        self.assertEqual(tr[0]["exit"], "ny_price")
        self.assertAlmostEqual(tr[0]["ret_pct"], 100 * (3500 / 3400 - 1) - tase.COST, places=2)
        self.assertEqual(tase.evaluate(FakeProv(d, 3250, 3300), d.isoformat(), p[:1]), [])   # gap 7.7% >= 6%: skipped
        self.assertEqual(len(tase.evaluate(FakeProv(date(2026, 12, 11), 3250, 3300), "2026-12-11", p[:1])), 1)  # old rule before
        self.assertNotIn(p[1]["name"], tase.morning_alert([dict(p[1])])[1])  # no morning line for a skipped stock


class RiskEnforcedTest(unittest.TestCase):
    """Owner 14.12 "שיעצור באמת": from RISK_SINCE the stop, the size cap and the day's loss stop really act."""
    t0 = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)

    def _plan(self, *syms, vol=1.0):
        return [dict(symbol=s, ta=s + ".TA", name=s, implied=100.0, implied_raw=10000.0, unit=100.0, vol20=vol)
                for s in syms]

    def _prov(self, paths, t0=None):
        t0 = t0 or self.t0

        class P:
            def intraday(self, sym, i, d):
                return S([Bar(t0 + timedelta(minutes=5 * k), o, h, lo, c, 1)
                          for k, (o, h, lo, c) in enumerate(paths[sym.split(".")[0]])])
        return P()

    def test_stop_closes_the_trade(self):
        p = self._prov({"AAA": [(9700, 9710, 9690, 9700), (9700, 9700, 9500, 9520), (9520, 9900, 9520, 9890)]})
        a = tase.live_rows(p, "2026-12-14", self._plan("AAA"), budget=20000, cap=None, equity=20000)["AAA"]
        self.assertEqual((a["exit_reason"], a["stop_pct"], a["ret_pct"]), ("stop", 2.0, -2.0))   # 2 x 1% move
        self.assertEqual(a["size_ils"], 10000)                       # half the account; a 2% stop needs no cut

    def test_wide_stop_cuts_the_size(self):
        p = self._prov({"AAA": [(9700, 9710, 9690, 9700)]})
        a = tase.live_rows(p, "2026-12-14", self._plan("AAA", vol=4.0), budget=20000, cap=None, equity=20000)["AAA"]
        self.assertEqual(a["stop_pct"], 8.0)
        self.assertEqual(a["size_ils"], 5000)                        # 8% of 5,000 = 400 = 2% of the account

    def test_day_loss_stop_closes_everything(self):
        down = [(9700, 9700, 9700, 9700), (9700, 9700, 9260, 9265), (9265, 9800, 9265, 9790)]
        p = self._prov({"AAA": down, "BBB": down})
        live = tase.live_rows(p, "2026-12-14", self._plan("AAA", "BBB", vol=4.0), budget=20000, cap=None, equity=20000)
        for t in live.values():                                      # each 5,000 at -4.5% = -450 together > 2% (400)
            self.assertEqual(t["exit_reason"], "day_stop")
            self.assertAlmostEqual(t["ret_pct"], -100 * (1 - 9265 / 9700) , places=2)
        self.assertEqual(len({t["exited_at"] for t in live.values()}), 1)

    def test_before_risk_day_nothing_changes(self):
        p = self._prov({"AAA": [(9700, 9710, 9690, 9700), (9700, 9700, 9500, 9520)]}, self.t0 - timedelta(days=5))
        a = tase.live_rows(p, "2026-12-09", self._plan("AAA"), budget=20000, cap=6667, equity=20000)["AAA"]
        self.assertIsNone(a["exit_reason"])
        self.assertIsNone(a["stop_pct"])

    def test_evening_uses_stop(self):
        from datetime import date
        d = date(2026, 12, 14)
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 12, 14, 7, tzinfo=timezone.utc), 3.5)[:1]
        tr = tase.evaluate(FakeProv(d, 3400, 3200), d.isoformat(), p, budget=20000, equity=20000)
        self.assertEqual(tr[0]["exit"], "stop")                      # low 3,200 went through the 5% stop
        self.assertAlmostEqual(tr[0]["ret_pct"], -tr[0]["stop_pct"] - tase.COST, places=3)
        live = {p[0]["symbol"]: dict(ret_pct=-1.2, exit_reason="day_stop")}
        tr = tase.evaluate(FakeProv(d, 3400, 3200), d.isoformat(), p, budget=20000, equity=20000, live=live)
        self.assertEqual(tr[0]["exit"], "day_stop")                  # the 5-minute record wins
        self.assertAlmostEqual(tr[0]["ret_pct"], -1.2 - tase.COST, places=3)


class TunedTest(unittest.TestCase):
    def test_from_15_12_gaps_075_to_4_and_stop_3x(self):
        self.assertEqual(tase.gap_range("2026-12-15"), (0.75, 4.0))
        self.assertEqual(tase.gap_range("2026-12-14"), (1.0, 6.0))
        from datetime import date
        r = dict(vol20=2.0)
        self.assertEqual(tase.stop_pct(None, r, date(2026, 12, 15)), 6.0)
        self.assertEqual(tase.stop_pct(None, r, date(2026, 12, 14)), 4.0)
        d = date(2026, 12, 15)
        p = tase.plan(FakeProv(None, 0, 0), datetime(2026, 12, 15, 7, tzinfo=timezone.utc), 3.5)[:1]
        self.assertEqual(len(tase.evaluate(FakeProv(d, 3470, 3480), d.isoformat(), p)), 1)     # 0.86% gap now trades
        self.assertEqual(tase.evaluate(FakeProv(d, 3340, 3400), d.isoformat(), p), [])         # 4.8% gap: not any more
        self.assertIn("פער מעל 4%", tase.morning_alert(p, "2026-12-15")[1])


class RiskThreePercentTest(unittest.TestCase):
    def test_three_percent_only_from_15_12(self):
        from tradinglab import tase
        # 5% stop on a ₪20,000 account: 2% risk caps the trade at ₪8,000, 3% at ₪12,000
        self.assertEqual(round(tase.risk_size(20000, 5, 20000, "2026-12-14")), 8000)
        self.assertEqual(round(tase.risk_size(20000, 5, 20000, "2026-12-15")), 12000)
        self.assertEqual(round(tase.risk_size(20000, 5, 20000)), 8000)
        self.assertEqual(tase.DAY_LOSS_STOP, 0.02)


if __name__ == "__main__":
    unittest.main()


def test_preopen_bar_without_volume_ignored():
    # 22.12: Yahoo adds a 09:55 Israel bar (opening auction quote, volume 0) before the first real bar; it made the
    # live step drop every stock on 21-22.12. The 10:00 bar is the real open.
    from datetime import datetime, timezone
    from types import SimpleNamespace as S
    from tradinglab import tase
    from tradinglab.core.bars import Bar
    t0 = datetime(2026, 12, 22, 8, 0, tzinfo=timezone.utc)      # 10:00 Israel

    class P:
        def intraday(self, sym, i, d):
            return S(bars=[Bar(t0.replace(hour=7, minute=55), 9700, 9700, 9700, 9700, 0),
                           Bar(t0, 9700, 9750, 9690, 9720, 5), Bar(t0.replace(minute=5), 9720, 9800, 9710, 9797, 5)])
    plan = [dict(symbol="AAA", ta="AAA.TA", name="אאא", implied=100.0, implied_raw=10000.0, unit=100.0)]
    live = tase.live_rows(P(), "2026-12-22", plan, budget=10000, cap=6667)
    assert list(live) == ["AAA"] and live["AAA"]["open"] == 97.0
