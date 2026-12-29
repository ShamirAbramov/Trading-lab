import os
import tempfile
import unittest
from datetime import date, datetime, timezone

from tradinglab import mix_paper as MX
from tradinglab.core.bars import Bar


def bar(day, o, c):
    return Bar(datetime.fromisoformat(day + "T14:30:00+00:00"), o, max(o, c), min(o, c), c, 1e6)


class MixPaperTest(unittest.TestCase):
    def test_start_split(self):
        b = MX.empty_book()
        self.assertAlmostEqual(MX.equity(b), 20000.0)
        self.assertAlmostEqual(b["crypto_ils"], 20000 * 0.629)

    def test_nights_need_next_open_and_count_once(self):
        b = MX.empty_book()
        bars = [bar("2026-12-22", 10, 10), bar("2026-12-23", 10, 20), bar("2026-12-24", 21, 21)]
        out = MX.add_nights(b, bars)
        self.assertEqual([n["day"] for n in out], ["2026-12-23"])          # the 22nd is before START, the 24th has no next
        self.assertAlmostEqual(out[0]["ret_pct"], 100 * (21 / 20 - 1 - 0.001), places=3)
        self.assertEqual(MX.add_nights(b, bars), [])
        self.assertAlmostEqual(b["ny_ils"], 20000 * 0.371 * (1 + 21 / 20 - 1 - 0.001))

    def test_crypto_third_of_return_only_after_start(self):
        b = MX.empty_book()
        lb = dict(closed=[dict(coin="WLD", signal_bar="2026-12-22T11:40:00+00:00", entered_at="2026-12-22T11:45:00+00:00",
                               closed_at="2026-12-22T17:45:00+00:00", ret_pct=4.0),
                          dict(coin="FIL", signal_bar="2026-12-23T08:00:00+00:00", entered_at="2026-12-23T08:05:00+00:00",
                               closed_at="2026-12-23T09:00:00+00:00", ret_pct=-6.0)])
        new = MX.add_crypto(b, lb)
        self.assertEqual([t["coin"] for t in new], ["FIL"])
        self.assertAlmostEqual(b["crypto_ils"], 20000 * 0.629 * (1 - 0.02))
        self.assertEqual(MX.add_crypto(b, lb), [])

    def test_deposit_keeps_return_and_rebalances(self):
        b = MX.empty_book()
        b["ny_ils"] *= 1.10                                                   # NY sleeve up 10%
        r0 = MX.summary(b)["return_pct"]
        MX.deposit_due(b, date(2027, 2, 3))                                  # Jan and Feb deposits
        s = MX.summary(b)
        self.assertEqual(s["deposited_ils"], 24000.0)
        self.assertAlmostEqual(s["return_pct"], r0, places=2)                # a deposit is not a profit
        self.assertAlmostEqual(b["crypto_ils"] / MX.equity(b), MX.W_CRYPTO * (1 - MX.W_BTC), places=6)   # 27.12: sleeves from 28.12; low-vol not started here
        MX.deposit_due(b, date(2027, 2, 20))
        self.assertEqual(MX.summary(b)["deposited_ils"], 24000.0)

    def test_tax_only_on_gain(self):
        b = MX.empty_book()
        self.assertEqual(MX.summary(b)["tax_if_sold_ils"], 0.0)
        b["ny_ils"] += 1000
        s = MX.summary(b)
        self.assertAlmostEqual(s["tax_if_sold_ils"], 250.0, places=2)
        self.assertAlmostEqual(s["after_tax_equity_ils"], 20750.0, places=2)

    def test_save_load(self):
        p = os.path.join(tempfile.mkdtemp(), "x", "book.json")
        b = MX.empty_book()
        MX.save(p, b)
        self.assertEqual(MX.load(p)["kind"], "mix_crypto_ny")


if __name__ == "__main__":
    unittest.main()
