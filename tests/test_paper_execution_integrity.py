"""Offline regressions: missing prices can't become paper fills, exits or overnight gaps."""
import os
import unittest
from unittest.mock import patch

import numpy as np
from tradinglab.strategylab import data, execution, features, strategies


class MissingMinutes(unittest.TestCase):
    def simulate(self, missing=None, zero=None):
        minute = np.arange(570, 960)
        p = np.full(390, 100.0)
        v = np.full(390, 100.0)
        if zero is not None:
            v[zero] = 0
        keep = minute != (570 + missing if missing is not None else -1)
        sd = data.from_minutes("AAA", minute[keep], np.repeat(np.datetime64("2023-03-01"), keep.sum()),
                               p[keep], p[keep] + 0.1, p[keep] - 0.1, p[keep], v[keep])
        f = features.build(sd)
        g = execution.gather(strategies.minute_arrays(sd, f), f, np.array([0]), np.array([1]))
        stop, level = np.array([99.]), np.array([100.])
        fill = execution.entry_fill(g, np.array([59]), level, stop, "break")
        return execution.simulate(g, fill, stop, level, "fixed2r")

    def test_missing_or_zero_volume_entry_not_filled(self):
        self.assertTrue(self.simulate()["valid"][0])
        for kwargs in (dict(missing=60), dict(zero=60)):
            with self.subTest(kwargs=kwargs):
                result = self.simulate(**kwargs)
                self.assertEqual(result["fill_min"][0], -1)
                self.assertFalse(result["valid"][0])

    def test_missing_minute_between_entry_and_exit_unresolved(self):
        for missing in (90, 384):
            with self.subTest(missing=missing):
                result = self.simulate(missing=missing)
                self.assertEqual(result["fill_min"][0], 60)
                self.assertEqual(result["reason"][0], "unresolved")
                self.assertFalse(result["valid"][0])
                self.assertTrue(np.isnan(result["ret"][0]))

    def test_missing_previous_session_blocks_research_signal(self):
        with patch.dict(os.environ, SL_NO_PIP="1"):
            from experiments import strategylab_run as run

        dates = np.repeat(np.busday_offset("2023-03-01", np.arange(23)), 390)
        minute = np.tile(np.arange(570, 960), 23)
        def sample(keep):
            p = np.full(keep.sum(), 100.)
            return data.from_minutes("AAA", minute[keep], dates[keep], p, p + .1, p - .1, p, 100 * p)

        base = sample(minute >= 570)
        missing = sample(dates != dates[-391])
        with patch.dict(run.G, SPY=base, QQQ=base), patch.object(run, "a_signals", return_value=[]):
            for sd, expected in ((base, 13), (missing, 11)):
                with patch.object(run, "load", return_value=sd):
                    self.assertEqual(run.worker("AAA")["elig_days"], expected)

    def test_worker_reports_unresolved_without_recording_return(self):
        with patch.dict(os.environ, SL_NO_PIP="1"):
            from experiments import strategylab_run as run

        dates = np.repeat(np.busday_offset("2023-03-01", np.arange(23)), 390)
        minute = np.tile(np.arange(570, 960), 23)
        keep = (dates != dates[-1]) | (minute != 660)
        p = np.full(keep.sum(), 100.)
        sd = data.from_minutes("AAA", minute[keep], dates[keep], p, p + .1, p - .1, p, 100 * p)
        with patch.dict(run.G, SPY=sd, QQQ=sd), patch.object(run, "load", return_value=sd):
            with patch.object(run, "a_signals", return_value=[(sd.n - 1, 59, 99., "fixture")]):
                report = run.worker("AAA")
        self.assertGreaterEqual(report["unresolved"]["break:fixed2r"], 1)
        row = report["trades"]["sid"] == -1
        self.assertTrue(np.isnan(report["trades"]["ret_fixed2r"][row]).all())
        self.assertEqual(report["trades"]["why"][row].tolist(), ["unresolved"])
