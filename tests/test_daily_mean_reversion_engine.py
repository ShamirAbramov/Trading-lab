"""Offline synthetic portfolio and clock regressions for the two mean-reversion arms."""
from datetime import date, timedelta
from types import SimpleNamespace as NS
import unittest

from tradinglab.daily_mean_reversion import run_replay


DAYS = tuple(date(2024, 1, 30)+timedelta(days=i) for i in range(19)
             if (date(2024, 1, 30)+timedelta(days=i)).weekday() < 5)


def bar(o=101, h=103, l=99, c=101, sma=102):
    return NS(open=o, high=h, low=l, close=c, sma5=sma)


def signal(symbol="AAA", trigger="A", score=99, day=DAYS[0]):
    return NS(symbol=symbol, trigger=trigger, score=score, signal_date=day, atr14=2.)


def fixture(rows=None, symbols=("AAA",)):
    return NS(sessions=DAYS, price_basis="synthetic", market_by_date=dict.fromkeys(DAYS, True),
              corp_actions_by_symbol={}, bars_by_symbol={s: {d: bar() for d in DAYS} for s in symbols},
              signals_by_date={DAYS[0]: tuple(rows if rows is not None else [signal()])})


def a(ds):
    return run_replay(ds)["variants"]["rsi2_no_dca"]


class MeanReversionEngineTests(unittest.TestCase):
    def test_four_independent_arms_and_monthly_accounting(self):
        x = fixture([signal(trigger="A"), signal(trigger="B")])
        r = run_replay(x)
        self.assertEqual(set(r["variants"]), {"rsi2_dca", "rsi2_no_dca", "three_down_dca", "three_down_no_dca"})
        self.assertFalse(r["trading_enabled"])
        for name, v in r["variants"].items():
            t, = v["trades"]
            self.assertEqual(t["trigger"], "A" if "rsi2" in name else "B")
            self.assertTrue(v["with_spy_filter"])
            self.assertEqual(len(v["equity_curve"]), len(DAYS))
            self.assertAlmostEqual(v["net_pnl"], t["net_pnl"])
            self.assertEqual(v["contributed_capital"], 0 if "no_dca" in name else 550)

    def test_closed_entry_session_sma_confirmation_exits_only_next_open(self):
        x = fixture()
        x.bars_by_symbol["AAA"][DAYS[1]] = bar(c=102, sma=100)
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(o=102, c=103, sma=101)
        t, = a(x)["trades"]
        self.assertEqual(t["entry_date"], DAYS[1].isoformat())
        self.assertEqual(t["exit_date"], DAYS[2].isoformat())
        self.assertEqual(t["exit_reason"], "close_above_sma5")
        self.assertAlmostEqual(t["exit_legs"][0]["price"], 102*.9992)
        self.assertEqual(t["commission"], 2.)

    def test_day_seven_market_on_close_and_protective_stop_has_priority(self):
        x = fixture()
        t, = a(x)["trades"]
        self.assertEqual(t["exit_date"], DAYS[7].isoformat())
        self.assertEqual(t["exit_reason"], "time_cap")
        x.bars_by_symbol["AAA"][DAYS[7]] = bar(l=92)
        t, = a(x)["trades"]
        self.assertEqual(t["exit_reason"], "stop")
        self.assertEqual(t["exit_date"], DAYS[7].isoformat())

    def test_hard_stop_immediate_and_gap_stop_uses_open(self):
        x = fixture()
        x.bars_by_symbol["AAA"][DAYS[1]] = bar(l=92)
        t, = a(x)["trades"]
        self.assertEqual(t["entry_date"], t["exit_date"])
        self.assertEqual(t["exit_reason"], "stop")
        self.assertLessEqual(t["planned_risk"], .015*t["equity_at_entry"])
        self.assertAlmostEqual(t["initial_stop"], 101*1.0008-2.5*2.)
        x.bars_by_symbol["AAA"][DAYS[1]] = bar()
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(92, 103, 89, 96)
        t, = a(x)["trades"]
        self.assertEqual(t["exit_reason"], "stop_gap")
        self.assertAlmostEqual(t["exit_legs"][0]["price"], 92*.9992)

    def test_four_slots_rank_by_known_score_then_symbol_and_strict_spy(self):
        syms = ("AAA","BBB","CCC","DDD","EEE")
        x = fixture([signal(s, score=60 if s == "AAA" else 90) for s in reversed(syms)], syms)
        r = a(x)
        self.assertEqual([r["symbol"] for r in r["trades"]], list(syms[1:]))
        self.assertEqual(r["rejections"]["position_cap"], 1)
        self.assertTrue(all(row["cash"] >= 0 for row in r["equity_curve"]))
        x.market_by_date[DAYS[0]] = False
        self.assertEqual(a(x)["rejections"]["spy_filter"], 5)
        del x.market_by_date[DAYS[0]]
        self.assertEqual(a(x)["rejections"]["spy_unknown"], 5)

    def test_no_repeat_when_position_held_on_signal_session_and_missing_day(self):
        x = fixture()
        x.bars_by_symbol["AAA"][DAYS[2]] = bar(c=102, sma=100)
        x.signals_by_date[DAYS[2]] = (signal(day=DAYS[2]),)
        r = a(x)
        self.assertEqual(r["trades_count"], 1)
        self.assertEqual(r["rejections"]["already_held"], 1)
        del x.bars_by_symbol["AAA"][DAYS[1]]
        x.signals_by_date.pop(DAYS[2])
        self.assertEqual(a(x)["rejections"]["missing_or_invalid_entry_bar"], 1)
        self.assertEqual(a(x)["trades_count"], 0)

    def test_unresolved_held_and_optional_evidenced_conversion_are_sensitivity(self):
        x = fixture()
        del x.bars_by_symbol["AAA"][DAYS[2]]
        r = a(x)
        self.assertTrue(r["metrics_are_sensitivity"])
        self.assertEqual(r["trades"][0]["exit_reason"], "missing_path_liquidation")
        x.research_settlements = {"AAA": {"effective": DAYS[2], "sale_date": DAYS[3], "successor": "BBB",
                                            "ratio": 1.025, "value_per_share_at_open": 105.}}
        r = a(x)
        self.assertTrue(r["metrics_are_sensitivity"])
        self.assertEqual(r["trades"][0]["exit_reason"], "corporate_conversion_sensitivity")
        self.assertEqual(r["modeled_conversions"][0]["successor"], "BBB")
