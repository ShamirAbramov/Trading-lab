import unittest

from tradinglab import smallcap_book as sb


def rec(sym, t, entry=10.0, stop=9.8, status="closed", ret=2.0, strategy="radar_a", exit_time=None):
    return dict(symbol=sym, strategy=strategy, signal_time=f"2026-12-23T{t}:00+00:00", entry=entry, stop=stop,
                target=entry + 2 * (entry - stop), status=status, ret_final=ret if status == "closed" else None,
                exit_time=exit_time or f"2026-12-23T20:55:00+00:00", outcome="target", exit=entry * (1 + ret / 100))


ADV = {"SMALL": 20e6, "SM2": 50e6, "SM3": 5e6, "BIG": 900e6}


class SmallcapBook(unittest.TestCase):
    def pick(self, rs):
        return sb.select(rs, lambda s, d: ADV.get(s))

    def test_only_small_grade_a_two_a_day(self):
        rs = [rec("BIG", "15:00"), rec("SMALL", "15:05"), rec("SM2", "15:10", strategy="radar_b"),
              rec("SM2", "15:20"), rec("SM3", "15:30")]
        self.assertEqual([r["symbol"] for r in self.pick(rs)], ["SMALL", "SM2"])

    def test_price_floor_and_unknown_adv(self):
        self.assertEqual(self.pick([rec("SMALL", "15:00", entry=1.5, stop=1.4), rec("NOPE", "15:05")]), [])

    def test_before_start_ignored(self):
        r = rec("SMALL", "15:00"); r["signal_time"] = "2026-12-22T15:00:00+00:00"
        self.assertEqual(self.pick([r]), [])

    def test_one_position_per_symbol(self):
        rs = [rec("SMALL", "15:00", status="open"), rec("SMALL", "15:30")]
        self.assertEqual(len(self.pick(rs)), 1)

    def test_sizing_and_pnl(self):
        d = sb.book(self.pick([rec("SMALL", "15:00", entry=10.0, stop=9.8, ret=2.0)]), fx=3.0)
        t = d["trades"][0]
        # risk 2.5% of 20,000 = 500 ILS / (0.2 USD x 3) = 833 shares; cap 1/3 of 20,000 / 30 = 222 shares
        self.assertEqual(t["shares"], 222)
        self.assertAlmostEqual(t["pnl_ils"], 222 * 10 * 3 * 0.02, places=2)
        self.assertEqual(d["n_trades"], 1)

    def test_open_trade_not_counted(self):
        d = sb.book(self.pick([rec("SMALL", "15:00", status="open")]), fx=3.0)
        self.assertEqual((d["n_trades"], len(d["open"]), d["equity_ils"]), (0, 1, 20000.0))


if __name__ == "__main__":
    unittest.main()
