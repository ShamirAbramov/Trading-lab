"""Synthetic NYSE data only. No feed, brokerage, or live application."""
import unittest

import _path  # noqa: F401
import numpy as np

from tradinglab.strategylab import data, execution, features, strategies

try:
    import pandas as pd
except ImportError:
    pd = None


def days(prices, volumes, dates=None, lengths=None, adjust=True):
    if dates is None:
        dates = np.busday_offset("2023-03-01", np.arange(len(prices)))
    n = lengths or [390] * len(prices)
    minutes = np.concatenate([570 + np.arange(size) for size in n])
    p = np.repeat(prices, n)
    return data.from_minutes("AAA", minutes, np.repeat(np.array(dates, dtype="datetime64[D]"), n),
                             p, p, p, p, np.repeat(volumes, n), adjust=adjust)


class SplitTests(unittest.TestCase):
    def test_missing_confirmation(self):
        for v in (0, 100, np.nan):
            sd = days([100, 50], [100, v])
            self.assertEqual(sd.C[0, -1], 100)
            self.assertFalse(sd.splits)
        self.assertEqual(days([100, 50], [100, 200]).C[0, -1], 50)

    def test_partial_reverse(self):
        for n in (234, 235, 390):
            sd = days([10, 20], [100, 100], lengths=[390, n])
            self.assertFalse(sd.reverse_splits)
            self.assertEqual(sd.C[0, -1], 10)
        self.assertEqual(days([10, 20], [100, 50]).C[0, -1], 20)

    def test_adjacent_events(self):
        k = np.repeat([1, 2, 1], [10, 3, 10])
        sd = days(100 / k, 100 * k)
        np.testing.assert_equal(sd.C, 100)
        np.testing.assert_equal(sd.V, 100)
        self.assertEqual((len(sd.splits), len(sd.reverse_splits)), (1, 1))

    def test_future_volume_does_not_revise_features(self):
        p = [8] * 15 + [4] * 8
        a = days(p, [10000] * 23)
        b = days(p, [10000] * 16 + [20000] * 7)
        self.assertNotEqual(a.splits, b.splits)
        fa, fb = features.build(a), features.build(b)
        for name in fa:
            np.testing.assert_allclose(fa[name][:15], fb[name][:15], equal_nan=True, err_msg=name)
        self.assertEqual(fb["pc"][14], 8)
        self.assertEqual(strategies.minute_arrays(b, fb)["O"][14, 0], 8)
        self.assertTrue(np.isnan(fb["pc"][15]))

    def test_closed_session(self):
        sd = days([100, 50, 100], [100, 78000, 100], ["2023-03-10", "2023-03-11", "2023-03-13"],
                  [390, 1, 390])
        self.assertEqual(sd.n, 2)
        np.testing.assert_equal(sd.C, 100)
        self.assertEqual(features.build(sd)["pc"][1], 100)

    def test_early_close_excluded(self):
        for n in (210, 390):
            sd = days([100, 110, 100], [100] * 3, ["2023-11-22", "2023-11-24", "2023-11-27"],
                      [390, n, 390])
            self.assertEqual(sd.n, 2)
            self.assertTrue(np.isnan(features.build(sd)["gap"][1]))

    def test_missing_session(self):
        sd = days([100, 110], [100, 100], ["2023-03-10", "2023-03-14"])
        self.assertTrue(np.isnan(features.build(sd)["pc"][1]))


@unittest.skipIf(pd is None, "research adapter requires pandas")
class MinuteTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(dict(ts=pd.date_range("2023-03-13 13:30", periods=390, freq="min", tz="UTC"),
                                    symbol="AAA", open=100., high=100., low=100., close=100., volume=100.))

    def load(self):
        return data.from_dataframe("AAA", self.df)

    def test_duplicate(self):
        for minute in (0, 10):
            with self.assertRaises(ValueError):
                data.from_dataframe("AAA", pd.concat([self.df, self.df.iloc[[minute]]]))

    def test_mixed(self):
        self.df.loc[30, "symbol"] = "BBB"
        with self.assertRaises(ValueError):
            self.load()

    def test_bad_close(self):
        self.df.loc[30, "close"] = 0
        self.df = self.df.drop(31)
        sd = self.load()
        np.testing.assert_equal(sd.C[0, 30:32], 100)
        self.assertEqual(sd.observed.sum(), 388)

    def test_premarket_order(self):
        self.df["ts"] -= pd.Timedelta(minutes=2)
        self.df.loc[0, ["open", "high", "low", "close"]] = 90
        self.df = self.df.iloc[::-1]
        self.assertEqual(self.load().pm_last[0], 100)

    def test_dst_and_nat(self):
        prev = self.df.copy()
        prev["ts"] -= pd.Timedelta(hours=71)
        prev.loc[389, "ts"] = pd.NaT
        self.df = pd.concat([prev, self.df])
        with self.assertWarns(RuntimeWarning):
            sd = self.load()
        np.testing.assert_equal(sd.observed.sum(1), [389, 390])

    def test_subminute(self):
        self.df["ts"] += pd.Timedelta(seconds=59)
        with self.assertWarns(RuntimeWarning):
            self.assertIsNone(self.load())

    def test_leading_gap(self):
        self.df = self.df.iloc[5:]
        sd = self.load()
        self.assertTrue(np.isnan(sd.C[0, :5]).all())
        self.assertTrue(np.isnan(features.build(sd)["open"][0]))

    def test_invalid_volume(self):
        for invalid in (-1, np.nan):
            frame = pd.concat([self.df.assign(ts=self.df.ts + pd.Timedelta(days=int(n)))
                               for n in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14)], ignore_index=True)
            frame.loc[9*390+60:9*390+64, "volume"] = invalid
            frame.loc[10*390+60:10*390+64, "volume"] = 280
            frame.loc[10*390+64:, ["open", "high", "low", "close"]] = 101
            sd = data.from_dataframe("AAA", frame)
            f = features.build(sd)
            self.assertAlmostEqual(f["rvol_bar"][-1, 12], 2.8)
            self.assertEqual(strategies.vol_breakout(f, {})["sig"][-1], -1)

    def trade(self):
        sd = self.load()
        f = features.build(sd)
        g = execution.gather(strategies.minute_arrays(sd, f), f, np.array([0]), np.array([1]))
        stop, level = np.array([99.]), np.array([100.])
        fill = execution.entry_fill(g, np.array([59]), level, stop, "break")
        return execution.simulate(g, fill, stop, level, "fixed2r")

    def test_missing_entry(self):
        self.assertTrue(self.trade()["valid"][0])
        self.df.loc[60, "volume"] = 0
        self.assertEqual(self.trade()["fill_min"][0], -1)
        self.df = self.df.drop(60)
        self.assertFalse(self.trade()["valid"][0])

    def test_missing_exit(self):
        self.df = self.df.drop(384)
        result = self.trade()
        self.assertEqual(result["fill_min"][0], 60)
        self.assertEqual(result["reason"][0], "unresolved")
        self.assertFalse(result["valid"][0])
        self.assertTrue(np.isnan(result["ret"][0]))


@unittest.skipIf(pd is None, "research runner requires pandas")
class ResearchRunner(unittest.TestCase):
    def test_missing_session_and_open_block_eligibility(self):
        from unittest.mock import patch
        import os
        with patch.dict(os.environ, SL_NO_PIP="1"):
            from experiments import strategylab_run as run

        def sample(mask):
            dates = np.repeat(np.busday_offset("2023-03-01", np.arange(23)), 390)
            minute = np.tile(np.arange(570, 960), 23)
            keep = mask(dates, minute)
            p = np.full(keep.sum(), 100.)
            return data.from_minutes("AAA", minute[keep], dates[keep], p, p+.1, p-.1, p, 100*p)

        base = sample(lambda d, m: m >= 570)
        missing = sample(lambda d, m: d != d[-391])
        late = sample(lambda d, m: (d != d[-1]) | (m != 570))
        with patch.dict(run.G, SPY=base, QQQ=base), patch.object(run, "a_signals", return_value=[]):
            for sd, expected in ((base, 13), (missing, 11), (late, 12)):
                with patch.object(run, "load", return_value=sd):
                    self.assertEqual(run.worker("AAA")["elig_days"], expected)
