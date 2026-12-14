import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab import entry
from tradinglab.core.bars import Bar

T0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def bars(closes):
    out, p = [], closes[0]
    for k, c in enumerate(closes):
        out.append(Bar(T0 + timedelta(minutes=k), p, max(p, c) + 0.01, min(p, c) - 0.01, c, 100))
        p = c
    return out


class EntryTest(unittest.TestCase):
    def test_rules_and_compare(self):
        b = bars([100, 99.6, 99.5, 99.8, 100.2, 100.6, 101.1] + [101.0] * 40)
        en = entry.entries(b, True)
        self.assertEqual(en["open"], (0, 100))
        self.assertEqual(en["delay_1"], (1, b[1].open))
        self.assertEqual(en["confirm"][0], 4)            # first green candle is index 3, enter on the next one
        self.assertIsNotNone(en["pullback_0.3"])
        c = entry.compare(b, True, 101.0, 3.0)
        self.assertAlmostEqual(c["open"], 1.0, places=2)  # bought at 100, sold at the New York price 101
        self.assertGreater(c["pullback_0.3"], c["open"])

    def test_archive_and_load(self):
        class P:
            def intraday(self, ta, i, d):
                return S(bars=bars([10, 10.1, 10.2]))
        with tempfile.TemporaryDirectory() as h:
            self.assertEqual(entry.archive(h, "2026-12-15", P(), ["AAA.TA"]), 1)
            got = entry.load_day(h, "2026-12-15", "AAA.TA")
            self.assertEqual(len(got), 3)
            self.assertEqual(got[-1].close, 10.2)


if __name__ == "__main__":
    unittest.main()
