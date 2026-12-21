"""Synthetic offline executions. Never inference of historical performance."""
from datetime import date, timedelta
from types import SimpleNamespace as NS
import unittest

from tradinglab.daily_swing import run_replay


DAYS = tuple(date(2024, 1, 30)+timedelta(days=i) for i in range(28)
             if (date(2024, 1, 30)+timedelta(days=i)).weekday() < 5)


def bar(o=101, h=102, l=100, c=101, sma=100):
    return NS(open=o, high=h, low=l, close=c, sma10=sma)


def ds(symbols=("AAA",), actions=None):
    return NS(sessions=DAYS, price_basis="synthetic", market_by_date={DAYS[0]: True},
              corp_actions_by_symbol=actions or {},
              bars_by_symbol={s: {d: bar() for d in DAYS} for s in symbols},
              signals_by_date={DAYS[0]: [NS(symbol=s, signal_date=DAYS[0], score=4.0,
                                           atr14=4.0, breakout=100.) for s in reversed(symbols)]})


class DailySwingEngineTests(unittest.TestCase):
    def test_stop_beats_target_on_entry_day_regardless_of_two_day_horizon(self):
        x = ds()
        x.bars_by_symbol["AAA"][DAYS[1]] = bar(101, 117, 94, 102)
        r = run_replay(x)
        self.assertEqual(len(r["variants"]), 8)
        self.assertFalse(r["trading_enabled"])
        for v in r["variants"].values():
            t, = v["trades"]
            self.assertEqual(t["entry_date"], DAYS[1].isoformat())
            self.assertEqual(t["exit_date"], DAYS[1].isoformat())
            self.assertEqual(t["exit_reason"], "stop")
            self.assertAlmostEqual(t["initial_stop"], 101 * 1.0008 - 6)
            self.assertLessEqual(t["planned_risk"], .015 * t["equity_at_entry"])
            self.assertEqual(t["commission"], 2)
            self.assertEqual(len(v["equity_curve"]), len(DAYS))

    def test_stop_gap_uses_observed_open_and_slippage(self):
        x = ds()
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(90, 108, 88, 101)
        t, = run_replay(x)["variants"]["fixed_no_spy_no_dca"]["trades"]
        self.assertEqual(t["exit_reason"], "stop_gap")
        self.assertAlmostEqual(t["exit_legs"][0]["price"], 90 * .9992)

    def test_partial_be_and_commissions(self):
        x = ds()
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(105, 115, 100, 110)
        t, = run_replay(x)["variants"]["trail_no_spy_no_dca"]["trades"]
        self.assertEqual([r["reason"] for r in t["exit_legs"]], ["partial_2R", "breakeven_same_bar"])
        self.assertEqual(sum(r["qty"] for r in t["exit_legs"]), t["qty"])
        self.assertEqual(t["commission"], 3.)

    def test_sma_exit_uses_following_open_and_not_earlier(self):
        x = ds()
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(105, 114, 102, 106, 107)
        x.bars_by_symbol["AAA"][DAYS[3]] = bar(106, 107, 105, 106)
        t, = run_replay(x)["variants"]["trail_spy_no_dca"]["trades"]
        self.assertEqual(t["exit_legs"][-1]["reason"], "sma10")
        self.assertEqual(t["exit_legs"][-1]["date"], DAYS[3].isoformat())
        self.assertEqual(t["exit_legs"][-1]["raw_price"], 106)

    def test_cash_cap_time_cap_equal_score_order_and_spy_unknown(self):
        x = ds(("AAA", "BBB", "CCC", "DDD"))
        x.market_by_date.clear()
        results = run_replay(x)["variants"]
        for v in (results["fixed_no_spy_no_dca"], results["trail_no_spy_no_dca"]):
            self.assertEqual([t["symbol"] for t in v["trades"]], ["AAA", "BBB", "CCC"])
            self.assertEqual(v["rejections"]["position_cap"], 1)
            self.assertTrue(all(t["exit_date"] == DAYS[10].isoformat() for t in v["trades"]))
            self.assertTrue(all(r["cash"] >= 0 for r in v["equity_curve"]))
        self.assertEqual(results["fixed_spy_no_dca"]["rejections"]["spy_unknown"], 4)

    def test_monthly_cash_addition_without_performance_distortion(self):
        x = ds()
        x.signals_by_date.clear()
        r = run_replay(x)["variants"]["fixed_no_spy_dca"]
        self.assertEqual(r["cash_flows"], [{"date": "2024-02-01", "amount": 550., "timing": "open",
                                            "equity_pre_flow": 6000.}])
        self.assertEqual(r["twr_pct"], 0)
        self.assertEqual(r["net_pnl"], 0)
        self.assertEqual(r["final_equity"], 6550.)

    def test_unresolved_held_rows_are_not_clean_returns(self):
        x = ds(("AAA", "BBB"), {"BBB": {DAYS[2]}})
        del x.bars_by_symbol["AAA"][DAYS[2]]
        r = run_replay(x)["variants"]["fixed_no_spy_no_dca"]
        self.assertEqual(r["status"], "sensitivity")
        self.assertEqual(len(r["unresolved"]), 2)
        self.assertEqual(len(r["open_positions"]), 1)
        self.assertEqual(r["open_positions"][0]["valuation_mark"], 0)
        self.assertEqual(r["trades"][0]["exit_reason"], "missing_path_liquidation")
        self.assertEqual(r["trades"][0]["exit_date"], DAYS[3].isoformat())
        self.assertTrue(r["metrics_are_sensitivity"])
        self.assertEqual(r["equity_curve"][2]["quarantined_positions"], 2)

    def test_missing_entry_cannot_jump_to_next_available_day(self):
        x = ds()
        del x.bars_by_symbol["AAA"][DAYS[1]]
        r = run_replay(x)["variants"]["fixed_no_spy_no_dca"]
        self.assertEqual(r["rejections"]["missing_or_invalid_entry_bar"], 1)
        self.assertFalse(r["trades"])
        self.assertFalse(r["open_positions"])
