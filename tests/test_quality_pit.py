"""Codex review (collab #1, 12:42): a data-quality gate must not see the rest of the day. Two series identical up to
the signal, one with every later bar missing: the live gate must give the same answer for both."""
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.brain import live
from tradinglab.core.bars import Bar

T0 = datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc)
SIG = T0 + timedelta(minutes=60)


class _Res:
    def __init__(self, bars):
        self.bars = bars


class P:
    def __init__(self, cut):
        self.cut = cut

    def intraday(self, s, iv, days):
        bars = [Bar(T0 + timedelta(minutes=5 * i), 10, 10.2, 9.9, 10.1, 1000) for i in range(78)]
        return _Res([b for b in bars if self.cut is None or b.time < self.cut])


class QualityIsPointInTime(unittest.TestCase):
    def test_bars_after_the_signal_do_not_change_the_gate(self):
        c = dict(symbol="X", market="us", signal_time=SIG.isoformat())
        full, cut = live.quality_for(P(None), c), live.quality_for(P(SIG), c)
        self.assertEqual(full, cut)
        self.assertEqual(full["bars"], 12)                          # 14:30..15:25 closed by 15:30

    def test_a_hole_after_the_signal_is_not_seen(self):
        c = dict(symbol="X", market="us", signal_time=SIG.isoformat())
        holed = live.quality_for(P(SIG + timedelta(minutes=5)), c)
        self.assertEqual(holed, live.quality_for(P(None), c))


if __name__ == "__main__":
    unittest.main()
