import random
import unittest
from datetime import date, timedelta

from tradinglab import ml
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series


def walk(sym, n, seed):
    rnd = random.Random(seed)
    out, d, p = [], date(2018, 1, 2), 100.0
    while len(out) < n:
        if cal.is_trading_day(d):
            o = p
            p = max(5.0, p * (1 + rnd.gauss(0, 0.015)))
            out.append(Bar(cal.session(d)[0], o, max(o, p) * 1.004, min(o, p) * 0.996, p, rnd.randint(500000, 2000000)))
        d += timedelta(days=1)
    return Series(sym, "1d", out, source="test")


def trades_from(series, rule, seed=3):
    """Fake research trades: entry the bar after a random signal bar; win decided by `rule(features)`."""
    rnd = random.Random(seed)
    out = []
    for s in series.values():
        for i in range(40, len(s.bars) - 1, 3):
            f = ml.features(s.bars, i)
            win = rule(f, rnd)
            out.append(dict(symbol=s.symbol, strategy=rnd.choice(["a", "b"]), entry_time=s.bars[i + 1].time.isoformat(),
                            r_multiple=1.0 if win else -1.0))
    return out


class MlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = {f"S{k}": walk(f"S{k}", 320, k) for k in range(8)}

    def test_no_lookahead(self):
        s = self.series["S1"]
        a = ml.features(s.bars[:200], 150)
        b = ml.features(s.bars, 150)
        self.assertEqual(a, b)

    def test_learns_real_pattern_and_activates(self):
        tr = trades_from(self.series, lambda f, r: (f["ret5"] > 0) if r.random() < 0.85 else (r.random() < 0.5))
        doc = ml.train(tr, self.series, "swing", log=lambda *a: None)
        self.assertGreater(doc["test"]["auc"], 0.65)
        self.assertTrue(doc["active"])
        self.assertGreater(doc["test"]["top_half_mean_r"], doc["test"]["base_mean_r"])
        p = ml.score(doc, self.series["S2"].bars, "a")
        self.assertTrue(0 < p < 1)

    def test_better_ranking_of_losers_stays_shadow(self):
        tr = trades_from(self.series, lambda f, r: (f["ret5"] > 0) if r.random() < 0.85 else (r.random() < 0.5))
        for t in tr:                                            # same pattern, but every trade family loses money
            t["r_multiple"] = 0.1 if t["r_multiple"] > 0 else -1.0
        doc = ml.train(tr, self.series, "swing", log=lambda *a: None)
        self.assertGreater(doc["test"]["auc"], 0.65)
        self.assertLess(doc["test"]["top_half_mean_r"], 0)
        self.assertFalse(doc["active"])

    def test_noise_stays_shadow(self):
        tr = trades_from(self.series, lambda f, r: r.random() < 0.5, seed=11)
        doc = ml.train(tr, self.series, "swing", log=lambda *a: None)
        self.assertFalse(doc["active"])
        self.assertIsNotNone(doc["model"])                     # still published for transparency

    def test_too_few(self):
        tr = trades_from({"S0": self.series["S0"]}, lambda f, r: True)[:50]
        doc = ml.train(tr, self.series, "swing", log=lambda *a: None)
        self.assertFalse(doc["active"])
        self.assertIsNone(doc["model"])

    def test_auc(self):
        self.assertEqual(ml.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(ml.auc([0.5, 0.5], [0, 1]), 0.5)


if __name__ == "__main__":
    unittest.main()
