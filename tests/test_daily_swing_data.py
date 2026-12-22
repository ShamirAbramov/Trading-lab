"""Offline data adapter tests. Fixtures use full NYSE session indices."""
from datetime import date
import unittest

import pandas as pd

from tradinglab.core.calendar import trading_days
from tradinglab.daily_swing_data import from_frame


class DailySwingData(unittest.TestCase):
    def fixture(self, *, raw=None, skip=None):
        days = list(trading_days(date(2024, 1, 2), date(2024, 5, 1)))[:70]
        records = []
        for symbol in ("AAA", "SPY"):
            for i, d in enumerate(days):
                if symbol == "AAA" and i == skip:
                    continue
                baseline = 20 + (i / 20)
                c = baseline if symbol == "SPY" or i != 65 else (baseline - .05) * 1.041
                r = dict(symbol=symbol, date=d, open=c-.15, high=c+.05, low=c-.35,
                         close=c, volume=2_200_000 if symbol == "AAA" and i == 65 else 1_000_000)
                if raw is not None:
                    r["raw_close"] = raw if i == 65 else c
                records.append(r)
        return days, pd.DataFrame(records)

    def test_causal_features_trigger_on_configured_day_only(self):
        d, f = self.fixture()
        ds = from_frame(f)
        self.assertIs(ds.market_by_date[d[65]], True)
        signal, = ds.signals_by_date[d[65]]
        self.assertEqual((signal.symbol, signal.signal_date), ("AAA", d[65]))
        self.assertAlmostEqual(signal.rvol, 2.2)
        self.assertAlmostEqual(signal.score, .041)
        self.assertAlmostEqual(signal.breakout, 23.25)
        self.assertGreater(signal.atr14, 0)
        self.assertIsNotNone(ds.bars_by_symbol["AAA"][d[65]].sma10)
        # Changing a later bar cannot change the earlier signal.
        f.loc[(f.symbol == "AAA") & (f.date == d[66]), ["open", "high", "low", "close"]] = [150, 160, 100, 155]
        self.assertEqual(from_frame(f).signals_by_date[d[65]][0], signal)

    def test_raw_close_controls_floor_when_available(self):
        d, f = self.fixture(raw=4.99)
        ds = from_frame(f)
        self.assertFalse(ds.signals_by_date.get(d[65]))
        self.assertAlmostEqual(ds.bars_by_symbol["AAA"][d[65]].raw_close, 4.99, places=5)

    def test_gap_in_equity_history_and_unavailable_spy(self):
        d, f = self.fixture(skip=60)
        ds = from_frame(f)
        self.assertFalse(ds.signals_by_date.get(d[65]))
        self.assertIsNone(ds.bars_by_symbol["AAA"].get(d[60]))
        self.assertEqual(ds.coverage["missing_between_observed_sessions"], 1)
        d, f = self.fixture()
        ds = from_frame(f[f.symbol == "AAA"])
        self.assertIsNone(ds.market_by_date[d[65]])
        self.assertEqual(ds.coverage["signals"], 1)  # strategy engine applies the SPY gate
        f.loc[f.symbol == "SPY", ["open", "high", "low", "close"]] = f.loc[
            f.symbol == "SPY", ["open", "high", "low", "close"]].to_numpy()[::-1]
        ds = from_frame(f)
        self.assertIs(ds.market_by_date[d[65]], False)
        self.assertEqual(len(ds.signals_by_date[d[65]]), 1)

    def test_duplicate_and_invalid_ohlc_never_fill_or_extend_history(self):
        d, f = self.fixture()
        bad = f[(f.date == d[60]) & (f.symbol == "AAA")].copy()
        f = pd.concat([f, bad], ignore_index=True)
        f.loc[(f.symbol == "AAA") & (f.date == d[61]), "high"] = -1
        ds = from_frame(f)
        self.assertEqual(ds.coverage["duplicate_rows"], 2)
        self.assertEqual(ds.coverage["invalid_ohlcv_rows"], 1)
        self.assertIsNone(ds.bars_by_symbol["AAA"].get(d[60]))
        self.assertIsNone(ds.bars_by_symbol["AAA"].get(d[61]))
        self.assertFalse(ds.signals_by_date.get(d[65]))
