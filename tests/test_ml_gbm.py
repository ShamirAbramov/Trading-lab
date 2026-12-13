"""Boosted decision stumps: learn a bend a straight line cannot, and stay quiet on noise."""
import random
import unittest

import _path  # noqa: F401
from tradinglab import ml


class GbmTest(unittest.TestCase):
    def _data(self, seed, n, pattern=True):
        r = random.Random(seed)
        X = [[r.gauss(0, 1) for _ in range(4)] for _ in range(n)]
        y = [1 if ((abs(x[0]) < 0.7) if pattern else r.random() < 0.5) ^ (r.random() < 0.15) else 0 for x in X]
        return X, y

    def test_learns_a_band_the_line_misses(self):
        X, y = self._data(1, 1500)
        Xt, yt = self._data(2, 800)
        g = ml.model_fit("gbm", X, y)
        line = ml.model_fit("logit", X, y)
        self.assertGreater(ml.auc([ml.model_predict(g, x) for x in Xt], yt), 0.8)
        self.assertLess(ml.auc([ml.model_predict(line, x) for x in Xt], yt), 0.6)

    def test_noise_stays_near_coin_flip(self):
        X, y = self._data(3, 1500, pattern=False)
        Xt, yt = self._data(4, 800, pattern=False)
        g = ml.model_fit("gbm", X, y)
        self.assertLess(abs(ml.auc([ml.model_predict(g, x) for x in Xt], yt) - 0.5), 0.07)


if __name__ == "__main__":
    unittest.main()
