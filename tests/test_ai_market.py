import random
import unittest
from datetime import date, timedelta

from tradinglab import ai_market, ml
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar


def bars_from(closes, vols=None, start=date(2015, 1, 2)):
    out, d = [], start
    for i, c in enumerate(closes):
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        out.append(Bar(cal.session(d)[0], c, c * 1.005, c * 0.995, c, (vols or [1e6] * len(closes))[i]))
        d += timedelta(days=1)
    return out


class S:
    def __init__(self, b):
        self.bars = b


class AiMarketTest(unittest.TestCase):
    def test_regimes_separate_bull_and_bear(self):
        rnd = random.Random(1)
        c, p = [], 100.0
        for i in range(1400):
            bull = (i // 350) % 2 == 0
            p *= 1 + (0.001 + rnd.gauss(0, 0.006) if bull else -0.0012 + rnd.gauss(0, 0.022))
            c.append(p)
        spy = bars_from(c)
        trades = [dict(strategy="x", entry_time=spy[i].time.isoformat(), r_multiple=1.0 if (i // 350) % 2 == 0 else -1.0)
                  for i in range(210, 1390, 2)]
        doc = ai_market.train_regimes(spy, trades, log=lambda *a: None)
        self.assertEqual(len(doc["names"]), 4)
        bull_now = ai_market.classify(doc, spy[:340])
        bear_now = ai_market.classify(doc, spy[:690])
        self.assertNotEqual(bull_now["regime"], bear_now["regime"])
        self.assertIn("עולה", bull_now["name"])
        self.assertGreater(bull_now["best"][0]["mean_r"], 0)       # in a bull mood the strategy measured as working

    def test_anomaly_flags_spike(self):
        rnd = random.Random(2)
        daily = {}
        for k in range(30):
            cl = [100 * (1 + rnd.gauss(0, 0.01)) for _ in range(80)]
            daily[f"N{k}"] = S(bars_from(cl, [1e6 * (1 + rnd.random() * 0.2) for _ in range(80)]))
        cl = [100 * (1 + rnd.gauss(0, 0.01)) for _ in range(79)] + [125.0]
        daily["SPIKE"] = S(bars_from(cl, [1e6] * 79 + [9e6]))
        out = ai_market.anomalies(daily, lambda s: "tech")
        self.assertEqual(out[0]["symbol"], "SPIKE")
        self.assertIn("נפח חריג", out[0]["why"])

    def test_knn_analogs(self):
        f = {k: 0.0 for k in ml.FEATURES}
        doc = dict(model=dict(mu=[0.0] * 16, sd=[1.0] * 16),
                   examples=[["a", 1.0] + [0.0] * 16] * 40 + [["a", -1.0] + [9.0] * 16] * 40)
        an = ml.analogs(doc, f, "a")
        self.assertEqual(an["win_pct"], 100.0)                       # nearest 40 are the identical winners
        self.assertIsNone(ml.analogs(doc, f, "other"))


if __name__ == "__main__":
    unittest.main()
