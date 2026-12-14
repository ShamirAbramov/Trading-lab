import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

from tradinglab import ta_index, tase
from tradinglab.core.bars import Bar


class S:
    def __init__(self, bars):
        self.bars = bars


class Prov:
    """60 weekdays up to 14.12.2026: indices rise 0.5% a day, banks +1% on the last day, one index missing."""
    def daily(self, sym, start, end):
        if sym == "TA90.TA":
            raise ValueError("no data")
        d, days = date(2026, 12, 14), []
        while len(days) < 60:
            if d.weekday() < 5:
                days.append(d)
            d -= timedelta(days=1)
        days.reverse()
        if sym in ta_index.BANKS:
            cl = [100.0] * 59 + [101.0]
        else:
            cl = [1000 * 1.005 ** i for i in range(60)]
        return S([Bar(datetime(x.year, x.month, x.day, 14, tzinfo=timezone.utc), c, c, c, c, 1)
                  for x, c in zip(days, cl) if datetime(x.year, x.month, x.day) < datetime(end.year, end.month, end.day)])


class TaIndexTest(unittest.TestCase):
    def test_snapshot_regime_and_line(self):
        snap = ta_index.snapshot(Prov(), date(2026, 12, 14))
        self.assertEqual(snap["day"], "2026-12-14")
        self.assertEqual(snap["regime"], "up")
        self.assertEqual(snap["indices"]["TA35.TA"]["chg_pct"], 0.5)
        self.assertNotIn("TA90.TA", snap["indices"])
        self.assertEqual(snap["indices"]["banks"]["chg_pct"], 1.0)
        ln = ta_index.line_he(snap)
        self.assertIn("ת\"א 35 +0.5%", ln)
        self.assertIn("מגמה עולה", ln)
        # the morning view: only closes up to the day before
        self.assertEqual(ta_index.snapshot(Prov(), date(2026, 12, 13))["day"], "2026-12-11")

    def test_regime_rules(self):
        self.assertEqual(ta_index.regime([100.0] * 10), None)
        self.assertEqual(ta_index.regime([100 * 0.99 ** i for i in range(60)]), "down")
        self.assertEqual(ta_index.regime([100.0] * 60), "side")

    def test_saved_next_to_the_day_and_split_by_regime(self):
        home = tempfile.mkdtemp()
        now = datetime(2026, 12, 15, 7, tzinfo=timezone.utc)
        snap = ta_index.snapshot(Prov(), date(2026, 12, 14))
        doc = ta_index.save(home, "morning", snap, now)
        self.assertEqual(doc["latest"]["kind"], "morning")
        tase.save_plan(home, "2026-12-15", [], now)
        tase.save_market(home, "2026-12-15", "market_morning", snap)
        tase.save_trades(home, "2026-12-15", [dict(side="קנייה", ret_pct=1.2, pnl_ils=10.0)], now)
        from tradinglab.core.io import read_json
        t = read_json(tase._path(home))
        self.assertEqual(t["days"]["2026-12-15"]["market_morning"]["regime"], "up")
        self.assertEqual(t["summary"]["by_regime"]["up"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
