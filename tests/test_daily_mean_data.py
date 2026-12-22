"""Causal mean-reversion signal and calendar coverage regressions; no feeds."""
from datetime import date
import unittest

import numpy as np
import pandas as pd

from tradinglab.core.calendar import trading_days
from tradinglab.daily_mean_data import from_frame, wilder_rsi2


class MeanData(unittest.TestCase):
    def sample(self):
        sessions = tuple(trading_days(date(2024, 1, 2), date(2025, 3, 1)))[:224]
        rows = []
        down = {217: 20.60, 218: 20.25, 219: 19.40}
        for sym in ("AAA", "SPY"):
            for i, d in enumerate(sessions):
                c = 10 + .05 * i
                if sym == "AAA":
                    c = down.get(i, c)
                rows.append(dict(symbol=sym, date=d, open=c+.02, high=c+.1, low=c-.15, close=c, volume=1_000_000))
        return sessions, pd.DataFrame(rows)

    def test_exact_wilder_seed_and_gap_reset(self):
        r = wilder_rsi2([10, 12, 11, 13, np.nan, 15, 14, 13, 13])
        self.assertTrue(np.isnan(r[[0, 1, 4, 5, 6]]).all())
        self.assertAlmostEqual(r[2], 100 * 1 / 1.5)
        self.assertAlmostEqual(r[3], 100 * 1.5 / 1.75)
        self.assertEqual(r[7], 0)
        self.assertEqual(wilder_rsi2([10, 10, 10])[2], 50)

    def test_two_independent_triggers_and_future_mutation(self):
        days, frame = self.sample()
        t = days[219]
        ds = from_frame(frame)
        self.assertIs(ds.market_by_date[t], True)
        a, b = ds.signals_by_date[t]
        self.assertEqual((a.symbol, a.trigger, b.symbol, b.trigger), ("AAA", "A", "AAA", "B"))
        self.assertGreater(a.atr14, 0)
        self.assertLess(a.rsi2, 10)
        self.assertGreaterEqual(b.drawdown5, .05)
        bar = ds.bars_by_symbol["AAA"][t]
        sma = frame.loc[(frame.symbol == "AAA") & frame.date.isin(days[215:220]), "close"].mean()
        self.assertAlmostEqual(bar.sma5, sma, places=5)
        frame.loc[(frame.symbol == "AAA") & (frame.date == days[220]), ["open", "high", "low", "close"]] = [99, 101, 98, 100]
        self.assertEqual(from_frame(frame).signals_by_date[t], (a, b))

    def test_market_and_stock_require_200_contiguous_observations(self):
        days, frame = self.sample()
        t = days[219]
        # Stock gate fails because a missing day falls inside its contiguous SMA200.
        ds = from_frame(frame.loc[~((frame.symbol == "AAA") & (frame.date == days[59]))])
        self.assertNotIn(t, ds.signals_by_date)
        self.assertEqual(ds.coverage["missing_between_observed_sessions"], 1)
        # Missing SPY must not change candidates; it makes market eligibility unknown.
        ds = from_frame(frame.loc[~((frame.symbol == "SPY") & (frame.date == days[59]))])
        self.assertIsNone(ds.market_by_date[t])
        self.assertEqual(len(ds.signals_by_date[t]), 2)
        self.assertEqual(ds.coverage["signals_A_market_approved"], 0)

    def test_raw_close_floor_and_same_basis_volume(self):
        days, frame = self.sample()
        t = days[219]
        m = (frame.symbol == "AAA") & (frame.date == t)
        frame["close_raw"] = frame.close
        frame.loc[m, "close_raw"] = 4.99
        ds = from_frame(frame)
        self.assertNotIn(t, ds.signals_by_date)
        # A differently-scaled raw close by itself is not paired to adjustment-basis volume.
        frame.loc[m, "close_raw"] = 5.0
        ds = from_frame(frame)
        a, b = ds.signals_by_date[t]
        self.assertTrue(a.raw_price_used)
        self.assertGreater(a.avg_dollar_volume, 10_000_000)
        self.assertEqual(a.avg_dollar_volume, b.avg_dollar_volume)

    def test_rolling_high_not_highest_close_and_strict_downs(self):
        days, frame = self.sample()
        t = days[219]
        # Alter only high at t. The close still satisfies the other trigger,
        # and B measures from that very high, not from historical closes.
        ds = from_frame(frame)
        prior = ds.signals_by_date[t][1].drawdown5
        frame.loc[(frame.symbol == "AAA") & (frame.date == t), "high"] = 22
        ds = from_frame(frame)
        self.assertGreater(ds.signals_by_date[t][1].drawdown5, prior)
        # One of the three days now ties its prior close instead of falling.
        changed = (frame.symbol == "AAA") & (frame.date == days[218])
        frame.loc[changed, ["open", "high", "low", "close"]] = [20.61, 20.7, 20.45, 20.60]
        self.assertNotIn("B", [s.trigger for s in from_frame(frame).signals_by_date.get(t, ())])
