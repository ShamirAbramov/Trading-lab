"""Market regimes: decided from earlier closes only, labels as documented."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import regime  # noqa: E402


class Regime(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 900)))

    def test_no_look_ahead(self):
        full = regime.spy_regimes(self.c)["label"]
        for cut in (300, 500, 899):
            part = regime.spy_regimes(self.c[:cut + 1])["label"]
            self.assertEqual(list(part), list(full[:cut + 1]))
        # changing today's close never changes today's label
        c2 = self.c.copy()
        c2[600] *= 0.5
        self.assertEqual(regime.spy_regimes(c2)["label"][600], full[600])

    def test_labels(self):
        r = regime.spy_regimes(self.c)
        self.assertEqual(r["label"][0], "na")
        self.assertTrue(set(r["label"][500:]) <= {f"{t}_{v}" for t in ("up", "down") for v in ("calm", "normal", "stormy")})
        up = np.linspace(100, 200, 300)
        self.assertEqual(regime.spy_regimes(up)["trend"][-1], "up")
        self.assertEqual(regime.spy_regimes(up[::-1])["trend"][-1], "down")

    def test_for_dates(self):
        d = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + 900)
        lab = regime.for_dates(d, self.c, np.array([d[700], np.datetime64("2030-01-01")]))
        self.assertEqual(lab[0], regime.spy_regimes(self.c)["label"][700])
        self.assertEqual(lab[1], "na")


if __name__ == "__main__":
    unittest.main()
