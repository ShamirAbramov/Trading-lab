import unittest
from datetime import datetime, timedelta, timezone

from tradinglab.scanner import _agree, _confluence


class E:
    pass


class ConfluenceTest(unittest.TestCase):
    def test_agree_window(self):
        t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
        e = E()
        e.signal_log = {"AAA": [(t0, "rsi2"), (t0 + timedelta(days=2), "donchian"), (t0 + timedelta(days=3), "high52"),
                                (t0 + timedelta(days=3), "donchian")]}
        self.assertEqual(_agree(e, "AAA", t0 + timedelta(days=1)), {"donchian", "high52"})
        self.assertEqual(_agree(E(), "AAA", t0), set())          # engines without a log (old pickles)

    def test_bonus_rules(self):
        base = dict(score=50.0)
        self.assertEqual(_confluence(base, "orb", {"orb"}, "day")["score"], 50.0)
        self.assertEqual(_confluence(base, "orb", {"orb", "vwap_reclaim"}, "day")["score"], 56.0)
        self.assertEqual(_confluence(base, "orb", {"orb", "a", "b", "c"}, "day")["score"], 62.0)   # capped
        self.assertEqual(_confluence(base, "rsi2", {"rsi2", "nr7"}, "swing")["score"], 50.0)        # not trend: no bonus
        self.assertEqual(_confluence(base, "donchian", {"donchian", "high52"}, "swing")["score"], 58.0)
        self.assertEqual(_confluence(dict(score=97.0), "donchian", {"donchian", "high52"}, "swing")["score"], 100.0)


if __name__ == "__main__":
    unittest.main()
