import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import momentum
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar


def series(drift, n=300, start=50.0, vol=1e6, wiggle=0.01):
    out, d, p, k = [], date(2025, 6, 2), start, 0
    while len(out) < n:
        if cal.is_trading_day(d):
            p *= 1 + drift + (wiggle if k % 2 else -wiggle)
            out.append(Bar(cal.session(d)[0], p, p * 1.01, p * 0.99, p, vol))
            k += 1
        d += timedelta(days=1)
    return type("S", (), {"bars": out})()


class MomentumTest(unittest.TestCase):
    def test_rank_prefers_steady_winners_and_filters(self):
        daily = {f"W{i}": series(0.002 + i * 0.0002) for i in range(25)}
        daily["LOSER"] = series(-0.002)
        daily["PENNY"] = series(0.004, start=1.0)                 # price < $5 -> excluded
        daily["THIN"] = series(0.004, vol=1000)                   # illiquid -> excluded
        daily["SPY"] = series(0.0005, start=400)                  # index excluded from picks
        r = momentum.rank(daily)
        syms = [x["symbol"] for x in r]
        self.assertEqual(len(r), 20)
        self.assertEqual(syms[0], "W24")
        for bad in ("LOSER", "PENNY", "THIN", "SPY"):
            self.assertNotIn(bad, syms)

    def test_frozen_price_takeover_target_excluded(self):
        daily = {f"W{i}": series(0.002 + i * 0.0002) for i in range(25)}
        frozen = series(0.004)                                      # big 12-month run-up ...
        pin = frozen.bars[-131].close                               # ... then pinned at a deal price
        frozen.bars[-130:] = [Bar(b.time, pin, pin * 1.001, pin, pin * (1.0005 if i % 2 else 1), b.volume)
                              for i, b in enumerate(frozen.bars[-130:])]
        daily["DEAL"] = frozen
        self.assertNotIn("DEAL", [x["symbol"] for x in momentum.rank(daily)])

    def test_rule_change_restarts_book(self):
        home = tempfile.mkdtemp()
        daily = {f"W{i}": series(0.002 + i * 0.0002) for i in range(25)}
        daily["SPY"] = series(0.0005, start=400)
        import json, os
        json.dump({"rule": 1, "start": "2026-01-01", "cash": 1.0, "holdings": {}, "history": [], "rebalances": [],
                   "month": "2026-12", "start_ils": 20000.0, "spy_start": 400}, open(os.path.join(home, "momentum_book.json"), "w"))
        d = momentum.update(home, daily, datetime(2026, 12, 7, 21, tzinfo=timezone.utc))
        self.assertEqual(d["start"], "2026-12-07")
        self.assertEqual(len(d["rebalances"]), 1)

    def test_rebalance_once_per_month_and_mark(self):
        home = tempfile.mkdtemp()
        daily = {f"W{i}": series(0.002 + i * 0.0002) for i in range(25)}
        daily["SPY"] = series(0.0005, start=400)
        t1 = datetime(2026, 12, 7, 21, tzinfo=timezone.utc)
        d1 = momentum.update(home, daily, t1)
        self.assertEqual(len(d1["holdings"]), 20)
        self.assertAlmostEqual(d1["equity"], 20000 * (1 - 0.002), places=0)     # first buy: full turnover cost
        d2 = momentum.update(home, daily, t1 + timedelta(days=1))
        self.assertEqual(len(d2["rebalances"]), 1)                               # same month: no new rebalance
        d3 = momentum.update(home, daily, datetime(2027, 1, 5, 21, tzinfo=timezone.utc))
        self.assertEqual(len(d3["rebalances"]), 2)
        self.assertEqual(d3["rebalances"][-1]["turnover"], 0.0)                  # same leaders: nothing traded


if __name__ == "__main__":
    unittest.main()
