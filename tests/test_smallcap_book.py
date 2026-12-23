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


class LimitExitView(unittest.TestCase):
    def test_target_exit_pays_no_spread(self):
        r = dict(ret_final=3.35, cost_pct=0.65, outcome="target", entry_time="2026-12-23T15:30:00+00:00",
                 exit_time="2026-12-23T17:00:00+00:00")
        # gross 4.00%; entry at 10:30 ET (60 min) -> 0.04% + 0.01%; target exit 0.01%
        self.assertAlmostEqual(sb.limit_exit_ret(r), 4.0 - 0.06, places=3)

    def test_stop_exit_pays_spread(self):
        r = dict(ret_final=-2.65, cost_pct=0.65, outcome="stop", entry_time="2026-12-23T14:40:00+00:00",
                 exit_time="2026-12-23T14:50:00+00:00")
        # gross -2.00%; entry at minute 10 -> 0.10% + 0.01%; stop at minute 20 -> 0.06% + 0.01%
        self.assertAlmostEqual(sb.limit_exit_ret(r), -2.0 - 0.18, places=3)

    def test_book_reports_both(self):
        rs = [rec("SMALL", "15:00")]
        rs[0].update(cost_pct=0.5, entry_time="2026-12-23T15:05:00+00:00")
        d = sb.book(sb.select(rs, lambda s, d: ADV.get(s)), fx=3.0)
        self.assertIn("equity_ils_limit_exit", d)
        self.assertGreater(d["equity_ils_limit_exit"], d["equity_ils"])


if __name__ == "__main__":
    unittest.main()


def test_overlapping_trade_sized_without_the_earlier_trades_future_pnl():
    """Dot QA 23.12 counterexample: two $10 stocks, stop 9.8, fx 3; the first enters 15:00 and exits 20:55 at +4%,
    the second enters 15:05 while the first is still open, so it is sized on the 20,000 ILS start: 222 shares."""
    from tradinglab import smallcap_book as SB
    a = dict(symbol="AAA", signal_time="2026-12-23T15:00:00+00:00", entry=10.0, stop=9.8, target=10.4, adv_usd=1e7,
             status="closed", ret_final=4.0, exit_time="2026-12-23T20:55:00+00:00", outcome="target", exit=10.4)
    b = dict(symbol="BBB", signal_time="2026-12-23T15:05:00+00:00", entry=10.0, stop=9.8, target=10.4, adv_usd=1e7,
             status="open")
    doc = SB.book([a, b], fx=3.0)
    assert doc["trades"][0]["shares"] == 222 and doc["open"][0]["shares"] == 222


def test_size_and_fx_kept_from_the_entry_run():
    from tradinglab import smallcap_book as SB
    b = dict(symbol="BBB", signal_time="2026-12-23T15:05:00+00:00", entry=10.0, stop=9.8, target=10.4, adv_usd=1e7,
             status="open")
    first = SB.book([b], fx=3.0)
    later = SB.book([dict(b, status="closed", ret_final=-2.0, exit_time="2026-12-23T16:00:00+00:00", outcome="stop")],
                    fx=3.6, prev=first)
    t = later["trades"][0]
    assert t["shares"] == first["open"][0]["shares"] and t["fx_entry"] == 3.0
