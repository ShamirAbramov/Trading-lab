"""Item 32 of the 41-item list: every value the replay, the SEC events and the Knowledge Center hand to a decision
must have been available at that moment. Here: the pre-open day features. Changing everything after today's first
minute (the rest of today and all later days) must not change any of them for today."""
import copy
import unittest

import _path  # noqa: F401
import numpy as np

from test_strategylab import synth
from tradinglab.replay import clock
from tradinglab.strategylab import features as feat


def same(a, b):
    return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


class PreOpen(unittest.TestCase):
    def test_pre_open_features_ignore_today_after_open_and_all_later_days(self):
        sd = synth("AAA", days=70, seed=5)
        spy = synth("SPY", days=70, seed=6, spikes=False)
        d = 60
        f0 = feat.build(sd, spy, spy)
        rng = np.random.default_rng(1)
        sd2, spy2 = copy.deepcopy(sd), copy.deepcopy(spy)
        for x in (sd2, spy2):
            for k in ("O", "H", "L", "C", "V"):
                a = getattr(x, k)
                a[d, 1:] *= rng.uniform(0.7, 1.3, a[d, 1:].shape)     # today after the first minute
                a[d + 1:] *= rng.uniform(0.7, 1.3, a[d + 1:].shape)   # every later day
            x.quality[d:] = rng.uniform(0, 1, x.quality[d:].shape)
        f1 = feat.build(sd2, spy2, spy2)
        checked = []
        for k in sorted(clock.PRE_OPEN):
            if k not in f0 or np.asarray(f0[k]).ndim != 1:
                continue
            self.assertTrue(same(np.asarray(f0[k])[d], np.asarray(f1[k])[d]), f"{k} on day {d} used later data")
            checked.append(k)
        self.assertGreaterEqual(len(checked), 12, checked)
        # sensitivity: the change is real, intraday values of that day do move
        moved = [k for k, a in f0.items() if np.asarray(a).ndim == 2 and not same(np.asarray(a)[d], np.asarray(f1[k])[d])]
        self.assertTrue(moved)

    def test_every_day_feature_is_classified(self):
        sd = synth("AAA", days=40, seed=7)
        spy = synth("SPY", days=40, seed=8, spikes=False)
        f = feat.build(sd, spy, spy)
        day_keys = {k for k, a in f.items() if np.asarray(a).ndim == 1}
        known = set(clock.PRE_OPEN) | set(clock.FUTURE_DAY) | set(clock.EVENT_MIN)
        self.assertEqual(day_keys - known, set(), "a day-level feature has no availability rule")


if __name__ == "__main__":
    unittest.main()
