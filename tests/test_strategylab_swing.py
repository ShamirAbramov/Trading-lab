"""Daily-bar rules shared by research and the forward record: same answers as the research scripts."""
import importlib.util
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import swing  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    os.environ["SW2_NO_PIP"] = os.environ["IX_NO_PIP"] = "1"
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "experiments", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bars(seed=1, n=700):
    rng = np.random.default_rng(seed)
    c = 40 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    o = c * np.exp(rng.normal(0, 0.02, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.integers(500_000, 3_000_000, n).astype(float) * np.where(rng.random(n) < 0.03, 5, 1)
    d = np.busday_offset(np.datetime64("2020-01-02"), np.arange(n))
    return d, o, h, l, c, v


class SwingParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pandas  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("pandas not installed (research scripts need it)")
        cls.sw2 = _load("strategylab_swing2")
        cls.ix = _load("strategylab_index")

    def test_signals_match_research(self):
        for seed in (1, 2, 3):
            d, o, h, l, c, v = bars(seed)
            a, atr, dv = swing.signals(o, h, l, c, v)
            b, atr2, dv2 = self.sw2.signals(dict(d=d, o=o, h=h, l=l, c=c, v=v), "X")
            for k in swing.ENTRIES:
                self.assertTrue(np.array_equal(a[k], b[k]), k)
            np.testing.assert_allclose(atr[20:], atr2[20:], rtol=1e-9)

    def test_trades_match_research(self):
        d, o, h, l, c, v = bars(4)
        b = dict(d=d, o=o, h=h, l=l, c=c, v=v)
        for i in range(250, 650, 17):
            for xn in swing.EXITS:
                r = swing.resolve(o, h, l, c, i + 1, 1.2, xn)
                t = self.sw2.trade(b, i, 1.2, xn)
                self.assertAlmostEqual(r["ret"], t[0], places=12)
                self.assertEqual(r["exit"], t[1])

    def test_open_trade_is_none(self):
        d, o, h, l, c, v = bars(5, 300)
        self.assertIsNone(swing.resolve(o, h * 0 + o * 1.0001, o * 0.9999, c * 0 + o, 298, 0.01, "t10"))

    def test_index_rules_match_research(self):
        d, o, h, l, c, v = bars(6, 900)
        for rule in swing.INDEX_RULES:
            a = swing.index_position(d, c, rule)
            b = self.ix.positions(dict(d=d, c=c, o=o), rule)
            self.assertTrue(np.array_equal(a[:-1], b[:-1]), rule)


if __name__ == "__main__":
    unittest.main()
