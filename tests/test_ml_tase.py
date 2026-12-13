"""Tel Aviv ML (shadow): samples use only what was known at the open, the walk-forward test finds a real pattern and
reports it honestly, and live scoring reads shekels vs agorot right."""
import random
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import ml_tase
from tradinglab.core.bars import Bar

UTC = timezone.utc


class S:
    def __init__(self, bars):
        self.bars = bars


def synthetic(n_days=1400, seed=7, pattern=True):
    """One pair. On ~30% of days Tel Aviv opens 2-5% off the New York price. If New York's last move was in the trade's
    direction the gap fills (profit), otherwise it widens by 1% (loss) - a pattern the model can learn."""
    rnd = random.Random(seed)
    base = datetime(2020, 1, 1, tzinfo=UTC)
    U, T, F = [], [], []
    u, fx = 10.0, 3.5
    prev_u, prev_fx = u, fx
    for i in range(n_days):
        day = base + timedelta(days=i)
        implied = prev_u * prev_fx * 100
        o = c = implied
        if i > 60 and rnd.random() < 0.3:
            g = rnd.uniform(0.02, 0.05) * rnd.choice([-1, 1])
            o = implied * (1 + g)
            s = 1 if g < 0 else -1                                  # long when it opened below
            us_move = s * (prev_u / (U[-2].close if len(U) > 1 else prev_u) - 1)
            good = us_move > 0 if pattern else rnd.random() < 0.5
            c = implied if good else o * (1 - s * 0.01)
        T.append(Bar(day + timedelta(hours=8), o, max(o, c), min(o, c), c, 1_000_000))
        u = u * (1 + rnd.gauss(0, 0.01))
        fx = fx * (1 + rnd.gauss(0, 0.002))
        U.append(Bar(day + timedelta(hours=21), u, u, u, u, 1000))
        F.append(Bar(day + timedelta(hours=21), fx, fx, fx, fx, 1))
        prev_u, prev_fx = u, fx
    return {"TSEM": U, "TSEM.TA": T, "ILS=X": F}


class MlTaseTest(unittest.TestCase):
    def setUp(self):
        self._pairs = ml_tase.PAIRS
        ml_tase.PAIRS = {"TSEM": "TSEM.TA"}

    def tearDown(self):
        ml_tase.PAIRS = self._pairs

    def test_features_ignore_the_future(self):
        D = synthetic(400)
        d = D["TSEM.TA"][300].time.date()
        o = D["TSEM.TA"][300].open
        a = ml_tase.feature_row(D["TSEM"], D["TSEM.TA"], D["ILS=X"], d, o, 0.5)
        b = ml_tase.feature_row(D["TSEM"][:250] + D["TSEM"][250:], D["TSEM.TA"][:300], D["ILS=X"], d, o, 0.5)
        self.assertEqual(a["x"], b["x"])                             # bars on/after d change nothing

    def test_walk_forward_finds_a_real_pattern(self):
        doc = ml_tase.build(synthetic(), datetime(2026, 1, 1, tzinfo=UTC))
        wf = doc["walk_forward"]
        self.assertGreater(doc["n_samples"], 300)
        self.assertGreater(wf["auc"], 0.7)
        self.assertGreater(wf["top_half_avg"], wf["bottom_half_avg"])
        self.assertTrue(doc["active"])
        self.assertEqual(doc["mode"], "shadow")

    def test_no_pattern_is_not_active(self):
        doc = ml_tase.build(synthetic(pattern=False, seed=3), datetime(2026, 1, 1, tzinfo=UTC))
        self.assertFalse(doc["active"])                              # noise must not pass the test

    def test_live_score_in_shekels(self):
        D = synthetic()

        class P:
            def daily(self, sym, start, end):
                return S([b for b in D[sym] if b.time.date() <= end])
        with tempfile.TemporaryDirectory() as h:
            doc = ml_tase.build(D, datetime(2026, 1, 1, tzinfo=UTC))
            last = D["TSEM.TA"][-1]
            day = (last.time + timedelta(days=1)).date()
            implied_ils = D["TSEM"][-1].close * D["ILS=X"][-1].close          # agorot / 100
            r = ml_tase.score(doc, P(), "TSEM", day.isoformat(), implied_ils * 0.97)
            self.assertIsNotNone(r)
            self.assertAlmostEqual(r["x"]["gap_abs"], 100 * (1 / 0.97 - 1), places=1)   # unit read right
            self.assertEqual(r["x"]["long"], 1.0)
            self.assertTrue(0 < r["prob"] < 1)
            self.assertEqual(r["n_samples"], doc["n_samples"])
            self.assertIsNone(ml_tase.ensure(h, None))                 # no file and no data: nothing


if __name__ == "__main__":
    unittest.main()
