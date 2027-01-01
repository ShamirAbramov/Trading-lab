"""Owner 01.01.2027 "להוסיף את המדד": S&P 500 index (SPY) as the fifth part of the combined paper book."""
import unittest
from datetime import date

from tradinglab import mix_paper as MX


class MixIndexTest(unittest.TestCase):
    def book(self):
        b = MX.empty_book()
        b.update(crypto_ils=3000.0, ny_ils=2000.0, btc_ils=2500.0, btc_started="2026-12-28", invvol_done="2026-12-30",
                 lowvol=dict(cash=0.0, units={"KO": 100.0}, last={"KO": 100.0}, signal=None, pending=None, entries=[]))
        return b

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(MX.W_IDX.values()), 1.0, places=6)

    def test_nothing_before_the_session(self):
        b = self.book()
        self.assertIsNone(MX.index_step(b, "2026-12-31", 600.0))
        self.assertNotIn("spy", b)

    def test_switch_once_at_the_session_close(self):
        b = self.book()
        tot = MX.equity(b)
        row = MX.index_step(b, MX.IDX_SESSION, 600.0)
        self.assertEqual(row["day"], MX.IDX_SESSION)
        after = MX.equity(b)
        self.assertAlmostEqual(tot - after, row["cost_ils"], places=1)
        self.assertGreater(row["cost_ils"], 0)
        for k, v in (("crypto_ils", "crypto"), ("ny_ils", "ny"), ("btc_ils", "btc")):
            self.assertAlmostEqual(b[k] / after, MX.W_IDX[v], places=6)
        self.assertAlmostEqual(MX.idx_value(b) / after, MX.W_IDX["spy"], places=6)
        self.assertAlmostEqual(MX.LV.value(b["lowvol"]) / after, MX.W_IDX["lowvol"], places=6)
        self.assertIsNone(MX.index_step(b, MX.IDX_SESSION, 600.0))          # once only
        self.assertEqual(len(b["rebalances"]), 1)

    def test_marks_forward_only(self):
        b = self.book()
        MX.index_step(b, MX.IDX_SESSION, 600.0)
        v0 = MX.idx_value(b)
        MX.index_step(b, "2027-01-05", 606.0)
        self.assertAlmostEqual(MX.idx_value(b), v0 * 1.01, places=6)
        MX.index_step(b, "2027-01-04", 500.0)                                # an older close is ignored
        self.assertAlmostEqual(MX.idx_value(b), v0 * 1.01, places=6)

    def test_deposit_keeps_the_five_weights(self):
        b = self.book()
        MX.index_step(b, MX.IDX_SESSION, 600.0)
        MX.deposit_due(b, date(2027, 2, 1))
        tot = MX.equity(b)
        self.assertAlmostEqual(MX.idx_value(b) / tot, MX.W_IDX["spy"], places=6)
        self.assertAlmostEqual(b["crypto_ils"] / tot, MX.W_IDX["crypto"], places=6)
        self.assertIn("spy_ils", MX.summary(b))


if __name__ == "__main__":
    unittest.main()
