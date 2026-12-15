import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import ml_us
from tradinglab.core.bars import Bar


class _Res:
    def __init__(self, bars):
        self.bars = bars


class P:
    def daily(self, s, a, b):
        return _Res([Bar(datetime(2026, 11, 1, 21, tzinfo=timezone.utc) + timedelta(days=i), 10, 10.5, 9.5, 10 + i * 0.01, 1e6)
                     for i in range(40)])

    def intraday(self, s, iv, days):
        return _Res([Bar(datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc), 10.5, 10.6, 10.4, 10.5, 1e5)])


class Seen:
    def __init__(self):
        self.x = None


class ServeSkew(unittest.TestCase):
    def test_nth_today_reaches_the_model(self):
        seen = {}
        doc = dict(model={"kind": "logit"}, kind="logit")
        orig = ml_us.ml.model_predict
        ml_us.ml.model_predict = lambda m, v: seen.setdefault("v", v) and 0.5 or 0.5
        try:
            setup = dict(score=90, rvol=3, change_pct=5, above_vwap_pct=1, risk_pct=2, minutes=60, nth_today=2)
            ml_us.score_event(doc, P(), "X", setup, "2026-12-15T15:30:00+00:00")
        finally:
            ml_us.ml.model_predict = orig
        self.assertEqual(seen["v"][ml_us.FEATS.index("nth_today")], 2.0)


if __name__ == "__main__":
    unittest.main()
