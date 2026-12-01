import random
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series
from tradinglab.core.costs import COMMISSIONS, CostModel
from tradinglab.core.fx import FxSeries
from tradinglab.core.indicators import ATR, EMA, MACD, RSI, SMA, Bollinger, RollingMax, RollingMin, StdDev

UTC = timezone.utc


class TestCalendar(unittest.TestCase):
    def test_holidays_2025(self):
        exp = {date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18),
               date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27),
               date(2025, 12, 25)}
        self.assertEqual(set(cal.holidays(2025)), exp)
        self.assertEqual(set(cal.early_closes(2025)), {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)})

    def test_holidays_2026(self):
        exp = {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
               date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25)}
        self.assertEqual(set(cal.holidays(2026)), exp)

    def test_observed_rules_2022(self):
        h = cal.holidays(2022)
        self.assertNotIn(date(2021, 12, 31), cal.holidays(2021))  # NY on Saturday not observed
        self.assertIn(date(2022, 6, 20), h)    # Juneteenth Sunday -> Monday
        self.assertIn(date(2022, 12, 26), h)   # Christmas Sunday -> Monday

    def test_dst_offsets(self):
        w = datetime(2026, 1, 15, 14, 30, tzinfo=UTC).astimezone(cal.ET)
        s = datetime(2026, 7, 15, 13, 30, tzinfo=UTC).astimezone(cal.ET)
        self.assertEqual((w.hour, w.minute), (9, 30))
        self.assertEqual((s.hour, s.minute), (9, 30))
        # transition day 2026-03-08: 06:59 UTC = 01:59 EST, 07:00 UTC = 03:00 EDT
        self.assertEqual(datetime(2026, 3, 8, 6, 59, tzinfo=UTC).astimezone(cal.ET).hour, 1)
        self.assertEqual(datetime(2026, 3, 8, 7, 0, tzinfo=UTC).astimezone(cal.ET).hour, 3)
        self.assertEqual(datetime(2026, 11, 1, 6, 0, tzinfo=UTC).astimezone(cal.ET).hour, 1)

    def test_matches_zoneinfo_if_available(self):
        try:
            from zoneinfo import ZoneInfo
            ny = ZoneInfo("America/New_York")
        except Exception:
            self.skipTest("no tzdata")
        t = datetime(2024, 1, 1, tzinfo=UTC)
        for _ in range(2000):
            t += timedelta(hours=random.Random(int(t.timestamp())).randint(1, 13))
            self.assertEqual(t.astimezone(cal.ET).utcoffset(), t.astimezone(ny).utcoffset(), t)

    def test_session_and_settlement(self):
        o, c = cal.session(date(2025, 11, 28))
        self.assertEqual(c.hour, 13)
        self.assertIsNone(cal.session(date(2025, 12, 25)))
        self.assertEqual(cal.settlement_date(date(2025, 12, 24)), date(2025, 12, 26))  # T+1 over holiday
        self.assertEqual(cal.settlement_date(date(2026, 1, 2)), date(2026, 1, 5))      # Fri -> Mon
        self.assertEqual(cal.settlement_date(date(2024, 5, 1)), date(2024, 5, 3))      # T+2 era
        self.assertEqual(cal.next_trading_day(date(2026, 4, 2)), date(2026, 4, 6))     # Good Friday


class TestIndicators(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        self.x = [100 + sum(rng.gauss(0, 1) for _ in range(k % 7 + 1)) for k in range(300)]

    def test_sma_ema(self):
        s = SMA(10)
        vals = [s.update(v) for v in self.x]
        self.assertIsNone(vals[8])
        self.assertAlmostEqual(vals[-1], sum(self.x[-10:]) / 10)
        e = EMA(10)
        out = [e.update(v) for v in self.x]
        self.assertIsNone(out[8])
        self.assertIsNotNone(out[9])

    def test_rsi_bounds_and_extremes(self):
        r = RSI(2)
        for v in range(1, 20):
            r.update(v)
        self.assertEqual(r.value, 100.0)
        r2 = RSI(14)
        vals = [r2.update(v) for v in self.x]
        self.assertTrue(all(0 <= v <= 100 for v in vals if v is not None))

    def test_std_rolling_minmax(self):
        sd = StdDev(20)
        for v in self.x:
            sd.update(v)
        w = self.x[-20:]
        m = sum(w) / 20
        self.assertAlmostEqual(sd.value, (sum((a - m) ** 2 for a in w) / 20) ** 0.5, places=6)
        mx, mn = RollingMax(15), RollingMin(15)
        for i, v in enumerate(self.x):
            mx.update(v); mn.update(v)
            if i >= 14:
                self.assertEqual(mx.value, max(self.x[i - 14:i + 1]))
                self.assertEqual(mn.value, min(self.x[i - 14:i + 1]))

    def test_atr_bollinger_macd(self):
        t = datetime(2026, 1, 1, tzinfo=UTC)
        a = ATR(14)
        for i, v in enumerate(self.x):
            a.update(Bar(t + timedelta(days=i), v, v + 1, v - 1, v, 1))
        self.assertGreater(a.value, 1.9)
        b = Bollinger(20, 2)
        for v in self.x:
            b.update(v)
        self.assertLess(b.lower, b.mid)
        self.assertLess(b.mid, b.upper)
        m = MACD()
        for v in self.x:
            m.update(v)
        self.assertIsNotNone(m.hist)


class TestCostsFx(unittest.TestCase):
    def test_ibkr_fixed(self):
        c = COMMISSIONS["ibkr_fixed"]
        self.assertEqual(c(10, 100), 1.0)               # min $1
        self.assertAlmostEqual(c(1000, 50), 5.0)        # 0.005 * 1000
        self.assertAlmostEqual(c(100, 0.5), 0.5)        # capped at 1% of $50

    def test_israel_broker_min(self):
        self.assertEqual(COMMISSIONS["israel_broker"](10, 100), 7.0)

    def test_fills_adverse(self):
        cm = CostModel()
        self.assertGreater(cm.buy_price(100, 1e9), 100)
        self.assertLess(cm.sell_price(100, 1e9, stop=True), cm.sell_price(100, 1e9))
        self.assertGreater(cm.spread_bps(1e6), cm.spread_bps(1e9))
        self.assertGreater(cm.sell_fees(100, 100), cm.buy_fees(100, 100))  # regulatory sell fees

    def test_fx_conversion(self):
        usd, cost = CostModel(fx_spread_bps=25).convert_ils_to_usd(20000, 3.7)
        self.assertAlmostEqual(usd + cost, 20000 / 3.7)
        self.assertAlmostEqual(cost, 20000 / 3.7 * 0.0025)

    def test_fx_series_no_lookahead(self):
        fx = FxSeries({date(2026, 1, 5): 3.6, date(2026, 1, 7): 3.7})
        self.assertEqual(fx.rate(date(2026, 1, 6)), 3.6)
        self.assertEqual(fx.rate(date(2026, 1, 7)), 3.7)
        self.assertEqual(FxSeries(fixed=3.65).rate(date(2020, 1, 1)), 3.65)
        with self.assertRaises(ValueError):
            FxSeries()

    def test_series_flags(self):
        t = datetime(2026, 1, 2, 14, 30, tzinfo=UTC)
        s = Series("aapl", "1d", [Bar(t, 1, 2, 1, 2, 5)], source="synthetic", synthetic=True)
        self.assertEqual(s.symbol, "AAPL")
        self.assertTrue(s.synthetic)


if __name__ == "__main__":
    unittest.main()
