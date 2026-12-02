import os
import tempfile
import unittest
from datetime import date, datetime, time, timedelta

import _path  # noqa: F401
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series
from tradinglab.core.costs import CostModel
from tradinglab.core.fx import FxSeries
from tradinglab.data.providers import SyntheticProvider
from tradinglab.engine.engine import DayEngine, Engine, EngineConfig, SwingEngine
from tradinglab.engine.risk import RiskConfig
from tradinglab.strategies import DAY_STRATEGIES, STRATEGIES, SWING_STRATEGIES, Buy, Sell, Strategy

FREE = CostModel.preset("zero", half_spread_bps=0, slippage_bps=0, stop_slippage_bps=0, sec_fee_rate=0,
                        taf_per_share=0, fx_spread_bps=0)
SCRIPT = {}


class _Scripted(Strategy):
    """Emits actions from SCRIPT[(symbol, bar_index)] — engine tests in isolation."""
    params = {}

    def setup(self):
        self.i = -1

    def on_bar(self, ctx):
        self.i += 1
        return SCRIPT.get((ctx.symbol, self.i))


class ScriptSwing(_Scripted):
    name, kind, title_he = "script_swing", "swing", "בדיקה"


class ScriptDay(_Scripted):
    name, kind, title_he = "script_day", "day", "בדיקה"


STRATEGIES[ScriptSwing.name] = ScriptSwing
STRATEGIES[ScriptDay.name] = ScriptDay


def daily(symbol, prices, start=date(2026, 1, 5)):
    """prices: list of (o,h,l,c) on consecutive trading days."""
    out, d = [], start
    for o, h, l, c in prices:
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        out.append(Bar(datetime.combine(d, time(9, 30), cal.ET), o, h, l, c, 5e6))
        d += timedelta(days=1)
    return Series(symbol, "1d", out, source="test")


def flat_days(symbol, n, p=100.0, start=date(2026, 1, 5)):
    return daily(symbol, [(p, p + 1, p - 1, p)] * n, start)


def intraday(symbol, day, n=78, p=100.0, step=5):
    o = datetime.combine(day, time(9, 30), cal.ET)
    return [Bar(o + timedelta(minutes=step * k), p, p + 0.2, p - 0.2, p, 1e5) for k in range(n)]


def swing_cfg(**kw):
    risk = kw.pop("risk", RiskConfig(max_positions=5, min_avg_dollar_volume=0, max_per_sector=10))
    return EngineConfig(mode="swing", costs=kw.pop("costs", FREE), fx=kw.pop("fx", FxSeries(fixed=4.0)),
                        risk=risk, **kw)


def run_swing(series, script, **kw):
    SCRIPT.clear()
    SCRIPT.update(script)
    e = Engine(swing_cfg(**kw), ["script_swing"], [s.symbol for s in series])
    return e.run(series), e


class TestSwingMechanics(unittest.TestCase):
    def test_next_open_entry_and_target(self):
        s = daily("AAA", [(100, 101, 99, 100), (100, 101, 99, 100), (101, 112, 100, 111), (111, 112, 110, 111)])
        r, _ = run_swing([s], {("AAA", 0): Buy(stop_pct=0.05, target_r=2)})
        t = r["trades"][0]
        self.assertEqual(t["entry"], 100)                          # next bar open
        self.assertEqual(t["entry_time"], s.bars[1].time.isoformat())
        self.assertEqual(t["reason"], "target")
        self.assertAlmostEqual(t["exit"], 110)

    def test_stop_first_on_ambiguous_bar(self):
        s = daily("AAA", [(100, 101, 99, 100), (100, 101, 99, 100), (100, 120, 90, 100), (100, 101, 99, 100)])
        r, _ = run_swing([s], {("AAA", 0): Buy(stop_pct=0.05, target_r=2)})
        self.assertEqual(r["trades"][0]["reason"], "stop")

    def test_gap_stop_and_gap_target(self):
        s = daily("AAA", [(100, 101, 99, 100), (100, 101, 99, 100), (80, 81, 79, 80)])
        r, _ = run_swing([s], {("AAA", 0): Buy(stop_pct=0.05)})
        self.assertEqual((r["trades"][0]["reason"], r["trades"][0]["exit"]), ("gap_stop", 80))
        s2 = daily("BBB", [(100, 101, 99, 100), (100, 101, 99, 100), (130, 131, 129, 130)])
        r2, _ = run_swing([s2], {("BBB", 0): Buy(stop_pct=0.05, target_r=2)})
        self.assertEqual((r2["trades"][0]["reason"], r2["trades"][0]["exit"]), ("gap_target", 130))

    def test_trailing_and_time_stop(self):
        up = [(100 + i, 101 + i, 99 + i, 100 + i) for i in range(8)] + [(107, 107, 100, 101)]
        r, _ = run_swing([daily("AAA", up)], {("AAA", 0): Buy(stop_pct=0.10, target_r=None, trail_dist=3)})
        t = r["trades"][0]
        self.assertEqual(t["reason"], "stop")
        self.assertAlmostEqual(t["stop"], 104)       # trailed from 90 up to close(107)-3
        r2, _ = run_swing([flat_days("AAA", 10)], {("AAA", 0): Buy(stop_pct=0.1, target_r=None, time_stop=3)})
        self.assertEqual((r2["trades"][0]["reason"], r2["trades"][0]["bars_held"]), ("time_stop", 3))

    def test_signal_exit_only_by_owner(self):
        r, _ = run_swing([flat_days("AAA", 6)], {("AAA", 0): Buy(stop_pct=0.1, target_r=None),
                                                  ("AAA", 2): Sell()})
        self.assertEqual(r["trades"][0]["reason"], "signal_exit")

    def test_sizing_respects_risk_budget(self):
        r, e = run_swing([flat_days("AAA", 4)], {("AAA", 0): Buy(stop_pct=0.02, target_r=None)},
                         costs=CostModel.preset("ibkr_fixed", half_spread_bps=3, slippage_bps=2))
        ev = [x for x in r["events"] if x["kind"] == "entry"][0]
        budget = r["start_usd"] * 0.005
        self.assertLessEqual(ev["risk_usd"], budget + 1e-6)
        self.assertGreater(ev["risk_usd"], budget * 0.5)

    def test_costs_and_fx(self):
        fx = FxSeries({date(2026, 1, 5): 4.0, date(2026, 1, 8): 3.0})
        cm = CostModel.preset("ibkr_fixed", fx_spread_bps=25)
        r, e = run_swing([flat_days("AAA", 6)], {("AAA", 0): Buy(stop_pct=0.05, target_r=None)}, costs=cm, fx=fx)
        self.assertAlmostEqual(r["start_usd"], 20000 / 4.0 * (1 - 0.0025))
        t = r["trades"][0]
        self.assertLess(t["pnl_usd"], 0)                    # flat prices: only costs
        self.assertGreater(t["fees_usd"], 0)
        last = list(r["daily_equity"].values())[-1]
        self.assertAlmostEqual(last, r["portfolio"]["equity_usd"] * 3.0, places=1)  # revalued at new FX

    def test_t_plus_1_settlement_cash_account(self):
        a = flat_days("AAA", 5)
        b = flat_days("BBB", 5)
        rc = RiskConfig(max_positions=5, min_avg_dollar_volume=0, max_per_sector=10, max_position_pct=1.0,
                        risk_per_trade_pct=0.09)
        script = {("AAA", 0): Buy(stop_pct=0.5, target_r=None), ("AAA", 1): None}
        SCRIPT.clear()
        SCRIPT.update(script)
        SCRIPT[("AAA", 1)] = None
        e = Engine(swing_cfg(risk=rc), ["script_swing"], ["AAA", "BBB"])
        e.feed([a, b], until=a.bars[1].time)
        pf = e.portfolio
        self.assertIn("AAA", pf.positions)
        cash_before = pf.cash
        pf_sym = pf.positions["AAA"]
        e._exit("AAA", 100, "signal_exit", a.bars[1].time, e.day)       # sell on day 2
        self.assertAlmostEqual(pf.cash, cash_before)                      # proceeds not yet settled
        self.assertGreater(pf.unsettled_total, 0)
        self.assertEqual(pf.unsettled[0][0], cal.settlement_date(e.day))
        pf.settle(cal.next_trading_day(e.day))
        self.assertEqual(pf.unsettled_total, 0)
        self.assertGreater(pf.cash, cash_before)

    def test_unsettled_cash_blocks_entry(self):
        rc = RiskConfig(max_positions=5, min_avg_dollar_volume=0, max_per_sector=10, max_position_pct=1.0,
                        risk_per_trade_pct=0.09)
        a, b = daily("AAA", [(100, 100.2, 99.8, 100)] * 6), daily("BBB", [(100, 100.2, 99.8, 100)] * 6)
        script = {("AAA", 0): Buy(stop_pct=0.01, target_r=None), ("AAA", 1): Sell(),
                  ("BBB", 2): Buy(stop_pct=0.01, target_r=None)}
        r, _ = run_swing([a, b], script, risk=rc)
        # AAA bought day2, sold day3 open (T+1 -> day4); BBB signal day3 close -> fill day4 OK (settled)
        bbb = [t for t in r["trades"] if t["symbol"] == "BBB"]
        self.assertTrue(bbb)
        script2 = {("AAA", 0): Buy(stop_pct=0.01, target_r=None), ("AAA", 1): Sell(),
                   ("BBB", 1): Buy(stop_pct=0.01, target_r=None)}
        r2, _ = run_swing([a, b], script2, risk=rc)
        rej = [x for x in r2["events"] if x["kind"] == "rejected" and x["symbol"] == "BBB"]
        self.assertTrue(rej and rej[0]["reason"] in ("no_cash", "size_zero"))


class TestFreshPortfolioSnapshot(unittest.TestCase):
    def test_result_before_first_bar_with_daily_fx(self):
        fx = FxSeries({date(2026, 1, 2): 3.2, date(2026, 1, 5): 3.25}, source="bank-of-israel")
        e = Engine(swing_cfg(fx=fx), ["script_swing"], ["AAA"])
        e._init_portfolio(date(2026, 1, 5))
        r = e.result()
        self.assertEqual(r["portfolio"]["fx_rate"], 3.25)
        self.assertAlmostEqual(r["portfolio"]["equity_ils"], 20000, delta=1)


class TestRiskGates(unittest.TestCase):
    def test_max_positions_and_sector(self):
        syms = ["NVDA", "AMD", "INTC", "KO"]
        series = [flat_days(s, 4) for s in syms]
        script = {(s, 0): Buy(stop_pct=0.05, target_r=None) for s in syms}
        rc = RiskConfig(max_positions=4, min_avg_dollar_volume=0, max_per_sector=2)
        r, _ = run_swing(series, script, risk=rc)
        opened = {t["symbol"] for t in r["trades"]}
        self.assertEqual(len(opened), 3)
        self.assertLessEqual(len(opened & {"NVDA", "AMD", "INTC"}), 2)
        self.assertIn("sector", r["risk"]["rejections"])

    def test_min_price_and_liquidity(self):
        cheap = daily("PENNY", [(3, 3.1, 2.9, 3)] * 4)
        r, _ = run_swing([cheap], {("PENNY", 0): Buy(stop_pct=0.1)})
        self.assertEqual(r["trades"], [])
        self.assertEqual(r["risk"]["rejections"].get("min_price"), 1)
        rc = RiskConfig(min_avg_dollar_volume=1e12, max_per_sector=9)
        r2, _ = run_swing([flat_days("AAA", 4)], {("AAA", 1): Buy(stop_pct=0.1)}, risk=rc)
        self.assertEqual(r2["risk"]["rejections"].get("liquidity"), 1)

    def test_daily_and_consecutive_loss_lock(self):
        syms = ["A1", "A2", "A3", "A4", "A5", "A6"]
        bars = {s: [(100, 101, 99, 100), (100, 101, 99, 100), (80, 81, 79, 80), (80, 81, 79, 80)] for s in syms}
        series = [daily(s, bars[s]) for s in syms]
        script = {(s, 0): Buy(stop_pct=0.05, target_r=None) for s in syms}
        script.update({(s, 2): Buy(stop_pct=0.05, target_r=None) for s in syms})
        rc = RiskConfig(max_positions=6, max_per_sector=9, min_avg_dollar_volume=0, max_consecutive_losses=3,
                        max_position_pct=0.2, cooldown_days=3, max_drawdown_halt_pct=0.5)
        r, _ = run_swing(series, script, risk=rc)
        self.assertEqual(r["risk"]["rejections"].get("weekly_loss"), 6)   # -600 USD > 3% weekly limit
        rc.weekly_loss_limit_pct = 0.9
        r, _ = run_swing(series, script, risk=rc)
        self.assertEqual(r["risk"]["rejections"].get("cooldown"), 6)      # 3 losses in a row -> cooldown
        self.assertEqual(len(r["trades"]), 6)

    def test_kill_switch_flattens_and_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            ks = os.path.join(d, "KILL")
            SCRIPT.clear()
            SCRIPT.update({("AAA", 0): Buy(stop_pct=0.1, target_r=None), ("AAA", 3): Buy(stop_pct=0.1)})
            s = flat_days("AAA", 6)
            e = Engine(swing_cfg(kill_switch_path=ks), ["script_swing"], ["AAA"])
            e.feed([s], until=s.bars[2].time)
            self.assertIn("AAA", e.portfolio.positions)
            open(ks, "w").close()
            r = e.run([s])
            self.assertEqual(r["trades"][0]["reason"], "kill_switch")
            self.assertEqual(len(r["trades"]), 1)
            self.assertIn("kill_switch", r["risk"]["rejections"])

    def test_drawdown_halt(self):
        crash = [(100, 101, 99, 100), (100, 101, 99, 100)] + [(100 - 9 * i, 101 - 9 * i, 90 - 9 * i, 91 - 9 * i)
                                                               for i in range(1, 8)]
        rc = RiskConfig(max_position_pct=1.0, risk_per_trade_pct=0.09, max_drawdown_halt_pct=0.05, max_heat_pct=1.0, daily_loss_limit_pct=0.5,
                        min_avg_dollar_volume=0, max_per_sector=9)
        r, _ = run_swing([daily("AAA", crash), flat_days("BBB", 9)],
                         {("AAA", 0): Buy(stop_pct=0.6, target_r=None), ("BBB", 5): Buy(stop_pct=0.1)}, risk=rc)
        self.assertTrue(r["risk"]["halted"])
        self.assertIn("halted", r["risk"]["rejections"])
        self.assertTrue(any(e["kind"] == "halt" for e in r["events"]))

    def test_portfolio_heat_cap(self):
        rc = RiskConfig(max_position_pct=1.0, risk_per_trade_pct=0.02, max_heat_pct=0.03, daily_loss_limit_pct=0.5,
                        min_avg_dollar_volume=0, max_per_sector=9, max_positions=5)
        r, e = run_swing([flat_days("AAA", 6), flat_days("BBB", 6)],
                         {("AAA", 0): Buy(stop_pct=0.1, target_r=None), ("BBB", 1): Buy(stop_pct=0.1, target_r=None)}, risk=rc)
        qty = {ev["symbol"]: ev["qty"] for ev in r["events"] if ev["kind"] == "entry"}
        self.assertEqual(qty, {"AAA": 10, "BBB": 5})        # 2% + 1% = the 3% total-risk cap; BBB trimmed

    def test_one_index_etf_at_a_time(self):
        from tradinglab.engine.risk import RiskManager
        rm = RiskManager(RiskConfig(min_avg_dollar_volume=0), 10000)
        d = date(2026, 1, 6)
        ok, why = rm.check("QQQ", d, 10000, {"SPY": object()}, 400, None, False)
        self.assertEqual((ok, why), (False, "sector"))
        self.assertTrue(rm.check("AAPL", d, 10000, {"SPY": object()}, 200, None, False)[0])

    def test_market_shock_breaker(self):
        spy = daily("SPY", [(100, 101, 99, 100), (100, 101, 99, 100), (100, 100, 95, 96), (96, 97, 95, 96), (96, 97, 95, 96)])
        r, _ = run_swing([spy, flat_days("AAA", 5)], {("AAA", 2): Buy(stop_pct=0.1), ("AAA", 3): Buy(stop_pct=0.1)})
        self.assertTrue(any(e["kind"] == "shock" for e in r["events"]))
        self.assertGreaterEqual(r["risk"]["rejections"].get("shock", 0), 1)

    def test_earnings_blackout_and_exit(self):
        s = flat_days("AAA", 8)
        bad = cal.to_et(s.bars[4].time).date()
        r, _ = run_swing([s], {("AAA", 0): Buy(stop_pct=0.1, target_r=None), ("AAA", 4): Buy(stop_pct=0.1)})
        SCRIPT.clear()
        SCRIPT.update({("AAA", 0): Buy(stop_pct=0.1, target_r=None), ("AAA", 4): Buy(stop_pct=0.1)})
        e = Engine(swing_cfg(), ["script_swing"], ["AAA"], blackout_fn=lambda sym, d: d == bad)
        r = e.run([s])
        self.assertEqual(r["trades"][0]["reason"], "earnings_exit")
        self.assertEqual(r["trades"][0]["exit_time"], s.bars[4].time.isoformat())

    def test_data_gap_flag(self):
        s = daily("AAA", [(100, 101, 99, 100), (100, 101, 99, 100), (150, 151, 149, 150), (150, 151, 149, 150)])
        r, _ = run_swing([s], {("AAA", 1): Buy(stop_pct=0.1)})
        self.assertEqual(r["risk"]["rejections"].get("data_check"), 1)
        self.assertTrue(any(e["kind"] == "data_warning" for e in r["events"]))

    def test_mode_mismatch(self):
        with self.assertRaises(ValueError):
            SwingEngine(strategies=["orb"])
        with self.assertRaises(ValueError):
            DayEngine(strategies=["rsi2"])


class TestDayEngine(unittest.TestCase):
    def day_cfg(self, **kw):
        risk = kw.pop("risk", RiskConfig(max_positions=3, min_avg_dollar_volume=0, max_per_sector=9))
        return EngineConfig(mode="day", costs=FREE, fx=FxSeries(fixed=4.0), risk=risk, **kw)

    def test_flat_before_close(self):
        d = date(2026, 1, 6)
        s = Series("AAA", "5m", intraday("AAA", d), source="test")
        SCRIPT.clear()
        SCRIPT[("AAA", 2)] = Buy(stop_pct=0.1, target_r=None)
        r = Engine(self.day_cfg(), ["script_day"], ["AAA"]).run([s])
        t = r["trades"][0]
        self.assertEqual(t["reason"], "session_flat")
        self.assertEqual(cal.to_et(datetime.fromisoformat(t["exit_time"])).strftime("%H:%M"), "15:55")
        self.assertTrue(t["day_trade"])

    def test_early_close_day(self):
        d = date(2025, 11, 28)  # 13:00 close
        s = Series("AAA", "5m", intraday("AAA", d, n=42), source="test")
        SCRIPT.clear()
        SCRIPT[("AAA", 2)] = Buy(stop_pct=0.1, target_r=None)
        r = Engine(self.day_cfg(), ["script_day"], ["AAA"]).run([s])
        self.assertEqual(cal.to_et(datetime.fromisoformat(r["trades"][0]["exit_time"])).strftime("%H:%M"), "12:55")

    def test_no_entries_late(self):
        d = date(2026, 1, 6)
        s = Series("AAA", "5m", intraday("AAA", d), source="test")
        SCRIPT.clear()
        SCRIPT[("AAA", 72)] = Buy(stop_pct=0.1)     # 15:30 close -> next bar 15:35 is inside last 30 min
        r = Engine(self.day_cfg(), ["script_day"], ["AAA"]).run([s])
        self.assertEqual(r["trades"], [])
        self.assertIn("after_cutoff", r["risk"]["rejections"])

    def test_pdt_on_small_margin_account(self):
        bars = []
        d = date(2026, 1, 5)
        for _ in range(5):
            bars += intraday("AAA", d)
            d = cal.next_trading_day(d)
        s = Series("AAA", "5m", bars, source="test")
        SCRIPT.clear()
        for k in range(5):
            SCRIPT[("AAA", k * 78 + 2)] = Buy(stop_pct=0.1, target_r=None)
        r = Engine(self.day_cfg(account="margin"), ["script_day"], ["AAA"]).run([s])
        self.assertEqual(len(r["trades"]), 3)
        self.assertIn("pdt", r["risk"]["rejections"])
        r2 = Engine(self.day_cfg(account="cash"), ["script_day"], ["AAA"]).run([s])
        self.assertEqual(len(r2["trades"]), 5)   # cash account: no PDT, settled-cash limited only


class TestRealStrategies(unittest.TestCase):
    """All 16 strategies: run, and no look-ahead (prefix invariance on synthetic data)."""

    @classmethod
    def setUpClass(cls):
        sp = SyntheticProvider(seed=5, vol=0.025)
        cls.syms = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA"]
        cls.daily = [sp.daily(s, date(2018, 1, 1), date(2025, 12, 31)) for s in cls.syms]
        cls.intra = [sp.intraday(s, "5m", 30, end=date(2025, 11, 26)) for s in cls.syms]

    def _prefix_check(self, mode, name, series):
        risk = RiskConfig(max_positions=6, min_avg_dollar_volume=0, max_per_sector=9)
        cfg = lambda: EngineConfig(mode=mode, risk=risk)  # noqa: E731
        full = Engine(cfg(), [name], self.syms).run(series)
        allt = sorted(b.time for s in series for b in s.bars)
        cut = allt[int(len(allt) * 0.6)]
        part = Engine(cfg(), [name], self.syms).run([s.slice(end=cut) for s in series])
        key = lambda t: (t["symbol"], t["entry_time"], t["exit_time"], t["qty"], t["exit"])  # noqa: E731
        f = [key(t) for t in full["trades"] if datetime.fromisoformat(t["exit_time"]) < cut and t["reason"] != "end_of_data"]
        p = [key(t) for t in part["trades"] if datetime.fromisoformat(t["exit_time"]) < cut and t["reason"] != "end_of_data"]
        self.assertEqual(f, p, f"{name}: look-ahead or state leak")
        return full

    def test_swing_strategies(self):
        produced = 0
        for name in SWING_STRATEGIES:
            r = self._prefix_check("swing", name, self.daily)
            produced += bool(r["trades"])
        self.assertGreaterEqual(produced, 6)

    def test_day_strategies(self):
        produced = 0
        for name in DAY_STRATEGIES:
            r = self._prefix_check("day", name, self.intra)
            produced += bool(r["trades"])
            self.assertTrue(all(t["day_trade"] for t in r["trades"]), name)
        self.assertGreaterEqual(produced, 4)

    def test_incremental_feed_equals_batch(self):
        full = SwingEngine(symbols=self.syms).run(self.daily)
        e = SwingEngine(symbols=self.syms)
        mid = self.daily[0].bars[len(self.daily[0].bars) // 2].time
        e.feed(self.daily, until=mid)
        e.feed(self.daily)
        e.close_all("end_of_data")
        r = e.result()
        self.assertEqual([t["entry_time"] for t in r["trades"]], [t["entry_time"] for t in full["trades"]])
        self.assertEqual(r["portfolio"]["equity_usd"], full["portfolio"]["equity_usd"])

    def test_synthetic_flag_propagates(self):
        r = SwingEngine(symbols=self.syms).run(self.daily)
        self.assertTrue(r["synthetic"])
        self.assertEqual(r["sources"], ["synthetic"])


if __name__ == "__main__":
    unittest.main()
