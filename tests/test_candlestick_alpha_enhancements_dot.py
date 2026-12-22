"""Synthetic point-in-time tests: no provider, broker, network, or live state."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from tradinglab.candlestick_engine.alpha_enhancements import (
    entry_window_allowed, higher_timeframe_trend, make_alpha_grid,
    prepare_alpha_tape, rank_relative_strength, relative_strength,
)


def crypto_frame(periods=1100, start="2024-01-01T00:00Z"):
    ix = pd.date_range(start, periods=periods, freq="5min")
    return pd.DataFrame({"close": 100.0 + np.arange(periods) / 20}, index=ix)


def frame_on_grid(grid, prices):
    return pd.DataFrame({"close": np.broadcast_to(prices, len(grid.closes)).copy()},
                        index=grid.closes - pd.Timedelta(minutes=grid.source_minutes))


class AlphaTrendTests(unittest.TestCase):
    def test_future_and_incomplete_4h_bucket_have_no_effect(self):
        frame = crypto_frame(periods=2600)
        signal = frame.index[48 * 50 + 17]
        current = higher_timeframe_trend(frame, signal, "CRYPTO")
        self.assertEqual(current.status, "ok")
        self.assertEqual(current.direction, "bullish")
        self.assertEqual(current.bar_end, frame.index[48 * 50])
        self.assertEqual(current.completed_bars, 50)
        # Change the partial current HTF candle AND all future observations.
        altered = frame.copy()
        altered.loc[altered.index >= current.bar_end, "close"] *= 10
        self.assertEqual(higher_timeframe_trend(altered, signal, "CRYPTO"), current)
        self.assertEqual(higher_timeframe_trend(frame[frame.index < signal], signal, "CRYPTO"), current)

    def test_equal_close_eligible_but_not_previous_minute(self):
        f = crypto_frame(periods=150)
        s = f.index[96]
        prior = higher_timeframe_trend(f, s - pd.Timedelta(minutes=1), "CRYPTO", ema_period=2)
        current = higher_timeframe_trend(f, s, "CRYPTO", ema_period=2)
        self.assertEqual(prior.status, "insufficient_history")
        self.assertEqual(current.status, "ok")
        self.assertEqual(current.bar_end, s)
        self.assertAlmostEqual(current.ema, (f.close.iloc[47] + f.close.iloc[95]) / 2)

    def test_missing_higher_bar_does_not_use_stale_ema(self):
        f = crypto_frame(periods=200)
        missing = f.drop(f.index[110])
        s = f.index[144]
        self.assertEqual(higher_timeframe_trend(missing, s, "CRYPTO", ema_period=2).status,
                         "missing_higher_bar")
        self.assertEqual(higher_timeframe_trend(missing, f.index[192], "CRYPTO", ema_period=2).status,
                         "insufficient_history")

    def test_equity_1h_regular_partial_terminal_and_dst(self):
        g = make_alpha_grid("2024-03-08T14:30Z", "2024-03-11T20:00Z", "EQUITY")
        self.assertEqual(len(g.closes), 156)
        self.assertEqual(len(g.higher_ends), 12)
        self.assertEqual(str(g.higher_ends[0]), "2024-03-08 15:30:00+00:00")
        self.assertEqual(str(g.higher_ends[6]), "2024-03-11 14:30:00+00:00")
        f = frame_on_grid(g, np.arange(len(g.closes), dtype=float) + 100)
        s = pd.Timestamp("2024-03-11 09:45", tz="America/New_York")
        m = higher_timeframe_trend(f, s, "EQUITY", ema_period=2)
        self.assertEqual(m.status, "ok")
        self.assertEqual(m.bar_end, g.higher_ends[5])
        # 30m tail of Friday isn't a fake 1h candle.
        self.assertEqual(m.completed_bars, 6)

    def test_half_day_short_tail_excluded(self):
        g = make_alpha_grid("2024-11-29T14:30Z", "2024-11-29T18:00Z", "EQUITY")
        self.assertEqual(len(g.closes), 42)
        self.assertEqual(len(g.higher_ends), 3)


class AlphaRSTests(unittest.TestCase):
    def test_exact_4h_returns_and_future_perturb(self):
        f = crypto_frame(100)
        b = f.copy()
        f.iloc[48, 0] = 103.0
        b.iloc[48, 0] = 100.5
        s = f.index[48] + pd.Timedelta(minutes=5)
        rs = relative_strength(f, b, s, "CRYPTO")
        self.assertEqual(rs.status, "ok")
        self.assertAlmostEqual(rs.excess_pct, 2.5)
        self.assertTrue(rs.strong)
        self.assertEqual(rs.anchor_time, s - pd.Timedelta(hours=4))
        later = f.copy()
        later.loc[later.index >= s, "close"] *= 999
        self.assertEqual(relative_strength(later, b, s, "CRYPTO"), rs)

    def test_equity_uses_trading_minutes_not_wall_time(self):
        g = make_alpha_grid("2024-11-27T14:30Z", "2024-11-29T18:00Z", "EQUITY")
        b = frame_on_grid(g, 100.0)
        f = b.copy()
        s = pd.Timestamp("2024-11-29 09:45", tz="America/New_York").tz_convert("UTC")
        i = g.closes.get_loc(s)
        f.iloc[i, 0] = 102.0
        o = prepare_alpha_tape(f, "EQUITY", grid=g)
        p = prepare_alpha_tape(b, "EQUITY", grid=g)
        r = relative_strength(o, p, s)
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.anchor_time, g.closes[i - 48])
        self.assertTrue(r.strong)
        self.assertGreater(s - r.anchor_time, pd.Timedelta(hours=4))
        self.assertEqual(r.lookback_clock, "regular_session_minutes")

    def test_missing_and_stale_not_zero_or_forward_filled(self):
        f = crypto_frame(100)
        s = f.index[60] + pd.Timedelta(minutes=5)
        self.assertEqual(relative_strength(f.drop(f.index[40]), f, s, "CRYPTO").status,
                         "asset_missing_window")
        self.assertEqual(relative_strength(f, f.iloc[:60], s, "CRYPTO").status,
                         "benchmark_missing_current")
        self.assertEqual(relative_strength(f, f.drop(f.index[20]), s, "CRYPTO").status,
                         "benchmark_missing_window")
        self.assertEqual(relative_strength(f, f, s + pd.Timedelta(seconds=1), "CRYPTO").status,
                         "asset_missing_current")

    def test_strict_strong_threshold(self):
        f = crypto_frame(100)
        s = f.index[48] + pd.Timedelta(minutes=5)
        b = f.copy()
        f.iloc[48, 0] = 101.5
        b.iloc[48, 0] = 100.0
        self.assertFalse(relative_strength(f, b, s, "CRYPTO").strong)
        f.iloc[48, 0] = 101.51
        self.assertTrue(relative_strength(f, b, s, "CRYPTO").strong)

    def test_rank_exact_scope_disjoint_cohorts_future_and_missing(self):
        f = crypto_frame(100)
        f.close = 100.0
        s = f.index[48] + pd.Timedelta(minutes=5)
        universe = {}
        for i in range(34):
            series = f.copy()
            series.loc[series.index[48], "close"] = 100 + i
            universe[f"S{i:02d}"] = series
        g = make_alpha_grid(f.index[0], f.index[-1], "CRYPTO")
        prep = {k: prepare_alpha_tape(v, "CRYPTO", grid=g) for k, v in universe.items()}
        benchmark = prepare_alpha_tape(f, "CRYPTO", grid=g)
        ranks = rank_relative_strength(prep, benchmark, s, "CRYPTO")
        self.assertEqual(ranks.status, "ok")
        self.assertEqual(ranks.top15, tuple(f"S{i:02d}" for i in range(33, 18, -1)))
        self.assertEqual(ranks.bottom15, tuple(f"S{i:02d}" for i in range(15)))
        self.assertEqual(ranks.valid_count, 34)
        tiny = rank_relative_strength({"X": prep["S01"], "Y": prep["S02"], "Z": None},
                                      benchmark, s, "CRYPTO")
        self.assertEqual(tiny.status, "partial_coverage")
        self.assertEqual(tiny.missing_symbols, ("Z",))
        self.assertEqual(tiny.top15, ("Y",))
        self.assertEqual(tiny.bottom15, ("X",))
        for series in universe.values():
            series.loc[series.index >= s, "close"] *= 10
        self.assertEqual(rank_relative_strength(universe, f, s, "CRYPTO"), ranks)


class SessionWindowTests(unittest.TestCase):
    def test_half_open_early_close_holiday_dst(self):
        z = "America/New_York"
        for text, expected in [("2024-03-11 09:44", False), ("2024-03-11 09:45", True),
                               ("2024-03-11 11:44", True), ("2024-03-11 11:45", False),
                               ("2024-03-11 14:00", True), ("2024-03-11 15:29", True),
                               ("2024-03-11 15:30", False), ("2024-11-29 14:01", False),
                               ("2024-11-29 10:00", True), ("2024-11-28 10:00", False)]:
            with self.subTest(text=text):
                self.assertEqual(entry_window_allowed(pd.Timestamp(text, tz=z), "EQUITY"), expected)
        self.assertTrue(entry_window_allowed(pd.Timestamp("2024-03-11T13:45Z"), "EQUITY"))
        self.assertTrue(entry_window_allowed(pd.Timestamp("2024-03-08T14:45Z"), "EQUITY"))
        self.assertTrue(entry_window_allowed(pd.Timestamp("2024-11-28T00:00Z"), "CRYPTO"))


if __name__ == "__main__":
    unittest.main()
