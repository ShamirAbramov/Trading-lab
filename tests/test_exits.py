"""Exit-geometry knobs: breakeven stop, chandelier trailing, x_* overrides (defaults must not change behaviour)."""
import unittest
from datetime import date, datetime, time, timedelta

import _path  # noqa: F401
from test_engine import SCRIPT, daily, run_swing
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar
from tradinglab.data.providers import SyntheticProvider
from tradinglab.engine.engine import Engine, EngineConfig
from tradinglab.strategies import DAY_STRATEGIES, STRATEGIES, SWING_STRATEGIES, Buy, Sell, make_strategy
from tradinglab.strategies.base import Context, SessionInfo, apply_exit_overrides


class TestEngineExitMechanics(unittest.TestCase):
    def test_breakeven_moves_stop_to_entry(self):
        # entry 100, stop 95 (R=5); close 106 >= +1R -> stop to 100; then a drop to 97 exits at 100, not 95
        px = [(100, 101, 99, 100), (100, 101, 99, 100), (101, 107, 100, 106), (105, 105, 97, 98)]
        r, _ = run_swing([daily("AAA", px)], {("AAA", 0): Buy(stop_pct=0.05, target_r=None, breakeven_r=1.0)})
        t = r["trades"][0]
        self.assertEqual(t["reason"], "stop")
        self.assertAlmostEqual(t["exit"], 100)
        r0, _ = run_swing([daily("AAA", px)], {("AAA", 0): Buy(stop_pct=0.05, target_r=None)})
        self.assertEqual(r0["trades"][0]["reason"], "end_of_data")       # without breakeven: still open

    def test_breakeven_not_triggered_below_threshold(self):
        px = [(100, 101, 99, 100), (100, 101, 99, 100), (101, 107, 100, 104), (104, 104, 97, 98)]
        r, _ = run_swing([daily("AAA", px)], {("AAA", 0): Buy(stop_pct=0.05, target_r=None, breakeven_r=1.0)})
        self.assertEqual(r["trades"][0]["reason"], "end_of_data")       # close 104 < 105 trigger; intrabar high ignored

    def test_chandelier_trails_from_highest_high(self):
        up = [(100 + i, 101 + i, 99 + i, 100 + i) for i in range(8)] + [(107, 107, 100, 101)]
        r, _ = run_swing([daily("AAA", up)], {("AAA", 0): Buy(stop_pct=0.10, target_r=None, trail_dist=3,
                                                              trail_ref="high")})
        t = r["trades"][0]
        self.assertEqual(t["reason"], "stop")
        self.assertAlmostEqual(t["stop"], 105)       # highest high 108 - 3 (close-based trail gives 104)

    def test_defaults_unchanged(self):
        b = Buy()
        self.assertIsNone(b.breakeven_r)
        self.assertEqual(b.trail_ref, "close")


def _ctx(close=100.0, vwap=100.0, mfo=60.0, in_pos=False, held=0):
    bar = Bar(datetime(2026, 1, 5, 10, 30, tzinfo=cal.ET), close, close, close, close, 1e5)
    s = SessionInfo(date(2026, 1, 5), close, close, mfo, 390 - mfo, close, close, vwap, 1e6, 10, 1.0)
    return Context("AAA", bar, bar.time, s, in_pos, close if in_pos else None, held)


class TestOverrides(unittest.TestCase):
    def test_apply_exit_overrides(self):
        b = Buy(stop_price=90, target_r=2.0, trail_dist=1.0, time_stop=5)
        self.assertIs(apply_exit_overrides(b, {}, 2.0), b)
        x = apply_exit_overrides(b, dict(x_stop_atr=3, x_target_r=0, x_trail_atr=2, x_trail_ref="high", x_be_r=1,
                                         x_time_stop=0), 2.0)
        self.assertEqual((x.stop_price, x.stop_dist, x.target_r, x.trail_dist, x.trail_ref, x.breakeven_r,
                          x.time_stop), (None, 6.0, None, 4.0, "high", 1, None))
        y = apply_exit_overrides(Buy(target_price=110, target_r=None), dict(x_target_r=3), 1.0)
        self.assertEqual((y.target_price, y.target_r), (None, 3))
        self.assertIsNone(apply_exit_overrides(b, dict(x_trail_atr=0), None).trail_dist)

    def test_every_strategy_accepts_exit_params_and_describe_is_clean(self):
        for n in SWING_STRATEGIES + DAY_STRATEGIES:
            s = make_strategy(n)
            self.assertEqual(s.describe(), n)
            self.assertIn("x_be_r", s.p)
            self.assertIn("x_be_r=1.0", make_strategy(n, x_be_r=1.0).describe())
        self.assertIn("x_vwap_exit", make_strategy("orb").p)
        with self.assertRaises(ValueError):
            make_strategy("donchian", x_vwap_exit=True)     # day-only knob

    def test_day_filters_and_vwap_exit(self):
        s = make_strategy("orb", x_skip_open_min=30, x_last_entry_min=120, x_vwap_exit=True)
        s.step = lambda ctx, a, v: Buy(stop_pct=0.01)
        s.day = date(2026, 1, 5)
        self.assertIsNone(s.on_bar(_ctx(mfo=20)))            # fill at 25 < 30
        self.assertIsInstance(s.on_bar(_ctx(mfo=25)), Buy)   # fill at 30
        self.assertIsNone(s.on_bar(_ctx(mfo=116)))           # fill at 121 > 120
        s.step = lambda ctx, a, v: None
        self.assertIsInstance(s.on_bar(_ctx(close=99, vwap=100, in_pos=True, held=2)), Sell)
        self.assertIsNone(s.on_bar(_ctx(close=101, vwap=100, in_pos=True, held=2)))
        self.assertIsNone(s.on_bar(_ctx(close=99, vwap=100, in_pos=False)))


class TestDefaultsReproduce(unittest.TestCase):
    """Explicitly passing the default x_* values must reproduce the shipped strategies trade for trade."""
    def test_identical_trades(self):
        sp = SyntheticProvider(seed=5)
        syms = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA"]
        sw = [sp.daily(s, date(2019, 1, 1), date(2025, 6, 30)) for s in syms]
        dy = [sp.intraday(s, "5m", 30) for s in syms]
        for mode, names, series in (("swing", SWING_STRATEGIES, sw), ("day", DAY_STRATEGIES, dy)):
            ex = dict(STRATEGIES[names[0]].exit_params)
            for n in names:
                a = Engine(EngineConfig(mode=mode), [(n, {})], syms).run(series)["trades"]
                b = Engine(EngineConfig(mode=mode), [(n, ex)], syms).run(series)["trades"]
                self.assertEqual(a, b, f"{mode}/{n}")


if __name__ == "__main__":
    unittest.main()



class OldPickleParamsTest(__import__("unittest").TestCase):
    def test_day_strategies_without_exit_params_run(self):
        """Day books pickled before the x_* knobs existed must keep scanning (KeyError 'x_vwap_exit' regression)."""
        import random
        from datetime import date, timedelta

        from tradinglab.core import calendar as cal
        from tradinglab.core.bars import Bar, Series
        from tradinglab.engine.engine import Engine, EngineConfig
        from tradinglab.strategies import DAY_STRATEGIES
        r, bars, p = random.Random(1), [], 100.0
        for d in (date(2026, 6, 1), date(2026, 6, 2)):
            o, c = cal.session(d)
            t = o
            while t < c:
                p *= 1 + r.gauss(0, 0.003)
                bars.append(Bar(t, p, p * 1.002, p * 0.998, p, 1e5))
                t += timedelta(minutes=5)
        e = Engine(EngineConfig(mode="day"), list(DAY_STRATEGIES), ["AAA"])
        for st in e.state["AAA"].strats.values():
            st.p = {k: v for k, v in st.p.items() if not k.startswith("x_")}
        e.run([Series("AAA", "5m", bars, source="t")])
