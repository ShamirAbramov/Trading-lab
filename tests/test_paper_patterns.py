import unittest

from tradinglab import paper_patterns as PP


def path(points, steps=12):
    """Piecewise-linear closes through the given turning points."""
    out = []
    for a, b in zip(points, points[1:]):
        for k in range(steps):
            out.append(a + (b - a) * k / steps)
    out.append(points[-1])
    return out


class HarmonicTest(unittest.TestCase):
    def test_bat_found_at_d(self):
        # X=100, A=150, B=128 (AB/XA 0.44), C=140 (BC/AB 0.55), D = 150 - 0.886*50 = 105.7
        c = [100.0] * 30 + path([100, 150, 128, 140, 104, 120])
        sig = PP.harmonic_signals(c, [True] * len(c))
        names = [s[1] for s in sig]
        self.assertIn("BAT", names)
        t, name, stop, tgt = [s for s in sig if s[1] == "BAT"][0]
        self.assertLessEqual(c[t], (150 - 0.886 * 50) * 1.01)
        self.assertAlmostEqual(stop, 100 - 0.02 * 50)
        self.assertAlmostEqual(tgt, 150)

    def test_not_liquid_no_signal(self):
        c = [100.0] * 30 + path([100, 150, 128, 140, 104, 120])
        self.assertEqual(PP.harmonic_signals(c, [False] * len(c)), [])

    def test_trade_exits(self):
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 101), ("d2", 94)])[2], "stop")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 111)])[2], "target")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d%d" % i, 101) for i in range(40)])[2], "time")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 101)])[2], "open")


class Opening15Test(unittest.TestCase):
    def bars(self, highs, lows=None, vol=1000):
        out = []
        for k, h in enumerate(highs):
            lo = (lows or [h - 1] * len(highs))[k]
            out.append((k * 5, h - 0.5, h, lo, h - 0.2, vol))
        return out

    def test_break_and_close(self):
        b = self.bars([10, 10.2, 10.1, 10.5, 10.6] + [10.4] * 73, lows=[9.5, 9.6, 9.7, 10.0, 10.2] + [10.1] * 73)
        tr = PP.opening15_trade(b, normal5=100)
        self.assertEqual(tr["entry_min"], 15)
        self.assertAlmostEqual(tr["entry_px"], 10.2)
        self.assertEqual(tr["reason"], "close")

    def test_low_volume_no_trade(self):
        b = self.bars([10, 10.2, 10.1, 10.5] + [10.4] * 74)
        self.assertIsNone(PP.opening15_trade(b, normal5=1000))

    def test_stop(self):
        b = self.bars([10, 10.2, 10.1, 10.5, 9.0] + [9] * 73, lows=[9.5, 9.6, 9.7, 10.0, 8.9] + [8.9] * 73)
        tr = PP.opening15_trade(b, normal5=100)
        self.assertEqual(tr["reason"], "stop")
        self.assertLess(tr["ret"], 0)

    def test_gap_candidates(self):
        rows = [("2026-12-%02d" % (i + 1), 10.0, 10.0, 3e6) for i in range(25)]
        rows.append(("2026-12-26", 10.6, 10.8, 3e6))
        got = PP.gap_candidates({"AAA": rows, "BBB": [(d, 10, 10, 1e3) for d, _, _, _ in rows]}, "2026-12-26")
        self.assertEqual([g[0] for g in got], ["AAA"])
        self.assertAlmostEqual(got[0][1], 0.06)


if __name__ == "__main__":
    unittest.main()
