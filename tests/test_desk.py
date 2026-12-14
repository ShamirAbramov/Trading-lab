import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab import desk
from tradinglab.core.bars import Bar

T0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def bars(rows):
    return [Bar(T0 + timedelta(minutes=5 * k), o, h, lo, c, 1) for k, (o, h, lo, c) in enumerate(rows)]


class DeskTest(unittest.TestCase):
    def test_portfolio_flags_one_sector(self):
        live = {s: dict(symbol=s, side="קנייה", size_ils=4000) for s in ("TSEM", "NVMI", "CAMT", "TEVA")}
        p = desk.portfolio(live)
        self.assertEqual(p["would_cut_ils"], 2400)          # 12,000 of 16,000 in chips; 60% = 9,600
        self.assertEqual(len(p["warnings"]), 2)              # one sector + all the same direction

    def test_manage_break_even_and_trailing(self):
        b = bars([(100, 100, 100, 100), (100, 103, 100, 102.5), (102.5, 102.5, 99, 99.5)])
        self.assertEqual(desk._manage(b, 100, True, 5.0, None, "break_even"), 0.0)     # +3% then back: out at entry
        self.assertAlmostEqual(desk._manage(b, 100, True, 5.0, None, "trailing"), 1.5)       # keeps half of the best 3%
        self.assertAlmostEqual(desk._manage(b, 100, True, 0.5, None, "break_even"), 0.0)

    def test_evening_record_without_key(self):
        class P:
            def intraday(self, sym, i, d):
                return S(bars=bars([(9700, 9800, 9690, 9790), (9790, 9790, 9600, 9650)]))
        with tempfile.TemporaryDirectory() as h:
            live = {"AAA": dict(symbol="AAA", ta="AAA.TA", name="אאא", side="קנייה", ret_pct=-0.5, stop_pct=3.0, size_ils=5000)}
            plan = [dict(symbol="AAA", implied_raw=10000.0)]
            trades = [dict(name="אאא", side="קנייה", ret_pct=-0.6, pnl_ils=-30.0, exit="close")]
            dd = desk.run_evening(h, P(), "2026-12-15", plan, live, trades, llm=None)
            self.assertEqual(dd["lessons"]["by"], "rules")
            self.assertIn("break_even_pct", dd["trade_manager"]["AAA"])
            self.assertEqual(desk._doc(h)["summary"]["trades"], 1)


if __name__ == "__main__":
    unittest.main()
