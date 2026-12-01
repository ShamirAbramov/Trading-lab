"""Hand-built scenarios proving each strategy's trigger logic fires (and does not fire) as specified."""
import unittest
from datetime import date, datetime, time, timedelta

import _path  # noqa: F401
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar
from tradinglab.strategies import Buy, Context, SessionInfo, Sell, make_strategy, STRATEGIES, DAY_STRATEGIES, SWING_STRATEGIES


def feed_intraday(strat, days):
    """days: list of (prev_close, [(o,h,l,c,v), ...]) -> list of actions; builds SessionInfo like the engine."""
    out = []
    d = date(2026, 1, 5)
    hist = {}
    for prev_close, bars in days:
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        o_dt, c_dt = cal.session(d)
        hi = lo = None
        cv = pv = 0.0
        for k, (o, h, l, c, v) in enumerate(bars):
            t = o_dt + timedelta(minutes=5 * k)
            hi = h if hi is None else max(hi, h)
            lo = l if lo is None else min(lo, l)
            cv += v
            pv += v * (h + l + c) / 3
            key = k
            hh = hist.setdefault(key, [])
            rvol = cv / (sum(hh) / len(hh)) if len(hh) >= 3 else None
            hh.append(cv)
            s = SessionInfo(d, bars[0][0], prev_close, 5.0 * k, (c_dt - t).total_seconds() / 60, hi, lo, pv / cv,
                            cv, k, rvol)
            b = Bar(t, o, h, l, c, v)
            out.append(strat.on_bar(Context("TST", b, t, s, False)))
        d += timedelta(days=1)
    return out


def feed_daily(strat, rows, in_position_after=None):
    out = []
    d = date(2020, 1, 2)
    for i, (o, h, l, c, v) in enumerate(rows):
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        t = datetime.combine(d, time(9, 30), cal.ET)
        s = SessionInfo(d, o, None, 0, 390, h, l, c, v, 0, None)
        inpos = in_position_after is not None and i > in_position_after
        out.append(strat.on_bar(Context("TST", Bar(t, o, h, l, c, v), t, s, inpos)))
        d += timedelta(days=1)
    return out


def quiet_day(p=100.0, n=78, v=1000):
    return [(p, p + 0.05, p - 0.05, p, v)] * n


class TestIntradayTriggers(unittest.TestCase):
    def test_orb(self):
        bars = [(100, 100.5, 99.5, 100, 1000)] * 3 + [(100, 101, 100, 100.9, 3000)] + quiet_day(n=74)
        acts = feed_intraday(make_strategy("orb"), [(99, bars)])
        buys = [(i, a) for i, a in enumerate(acts) if isinstance(a, Buy)]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0][0], 3)
        self.assertEqual(buys[0][1].stop_price, 99.5)
        # range too narrow -> no trade
        acts = feed_intraday(make_strategy("orb", min_range_pct=0.05), [(99, bars)])
        self.assertFalse(any(isinstance(a, Buy) for a in acts))

    def test_gap_go(self):
        day = [(103, 104, 102.8, 103.8, 5000), (103.8, 104.5, 103.5, 104.4, 4000)] + quiet_day(104.4, 76)
        acts = feed_intraday(make_strategy("gap_go"), [(100, day)])
        b = [a for a in acts if isinstance(a, Buy)]
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0].stop_price, 102.8)
        acts = feed_intraday(make_strategy("gap_go"), [(102, day)])   # gap only 1% -> nothing
        self.assertFalse(any(isinstance(a, Buy) for a in acts))

    def test_gap_reversal_targets_gap_fill(self):
        day = [(95, 95.5, 94, 94.5, 5000)] * 3 + [(94.5, 96, 94.4, 95.8, 5000)] + quiet_day(95.8, 74)
        acts = feed_intraday(make_strategy("gap_reversal"), [(100, day)])
        b = [a for a in acts if isinstance(a, Buy)]
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0].target_price, 100)   # room to fill the gap >= 1.5R
        self.assertEqual(b[0].stop_price, 94)

    def test_hod_breakout_needs_rvol(self):
        days = [(100, quiet_day())] * 3
        brk = quiet_day(n=20) + [(100, 100.06, 99.98, 100.05, 1000)] * 1 + [(100.05, 101, 100, 100.9, 90000)] \
            + quiet_day(100.9, 56)
        acts = feed_intraday(make_strategy("hod_breakout"), days + [(100, brk)])
        buys = [a for a in acts if isinstance(a, Buy)]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0].tag, "hod_breakout")

    def test_vwap_reclaim(self):
        day = quiet_day(n=8) + [(100, 100, 98.9, 99, 1000)] * 4 + [(99, 100.6, 99, 100.5, 5000)] + quiet_day(100.5, 65)
        acts = feed_intraday(make_strategy("vwap_reclaim"), [(100, quiet_day()), (100, day)])
        b = [a for a in acts if isinstance(a, Buy)]
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0].stop_price, 98.9)

    def test_no_entry_late_in_day(self):
        day = quiet_day(n=70) + [(100, 103, 100, 102.9, 99000)] + quiet_day(102.9, 7)
        for name in ("hod_breakout", "ema_pullback", "vwap_reclaim", "bb_squeeze"):
            acts = feed_intraday(make_strategy(name), [(100, quiet_day())] * 3 + [(100, day)])
            late = [i for i, a in enumerate(acts) if isinstance(a, Buy) and i % 78 >= 66]
            self.assertEqual(late, [], name)


class TestSwingTriggers(unittest.TestCase):
    def test_rsi2_buy_and_exit(self):
        up = [(100 + i * 0.3, 101 + i * 0.3, 99 + i * 0.3, 100 + i * 0.3, 1e6) for i in range(210)]
        p = up[-1][3]
        dips = [(p - 1, p - 0.5, p - 2, p - 1.5, 1e6), (p - 1.5, p - 1.4, p - 3.2, p - 3, 1e6)]
        acts = feed_daily(make_strategy("rsi2"), up + dips)
        self.assertIsInstance(acts[-1], Buy)
        rec = (p - 3, p + 3, p - 3, p + 2.5, 1e6)
        acts2 = feed_daily(make_strategy("rsi2"), up + dips + [rec], in_position_after=len(up) + 1)
        self.assertIsInstance(acts2[-1], Sell)

    def test_donchian(self):
        rows = [(100, 101, 99, 100, 1e6)] * 60 + [(100, 103, 100, 102.5, 1e6)]
        acts = feed_daily(make_strategy("donchian"), rows)
        self.assertIsInstance(acts[-1], Buy)
        self.assertFalse(any(isinstance(a, Buy) for a in acts[:-1]))

    def test_nr7_inside_bar(self):
        rows = [(100, 102, 98, 100, 1e6)] * 60 + [(100, 100.5, 99.5, 100.2, 1e6), (100.2, 101.5, 100, 101.2, 1e6)]
        acts = feed_daily(make_strategy("nr7", trend=20), rows)
        self.assertIsInstance(acts[-1], Buy)
        self.assertEqual(acts[-1].stop_price, 99.5)

    def test_high52_needs_volume(self):
        rows = [(100, 101, 99, 100, 1e6)] * 260
        acts = feed_daily(make_strategy("high52"), rows + [(100, 103, 100, 102.5, 1e6)])
        self.assertIsNone(acts[-1])
        acts = feed_daily(make_strategy("high52"), rows + [(100, 103, 100, 102.5, 3e6)])
        self.assertIsInstance(acts[-1], Buy)

    def test_registry(self):
        self.assertEqual(len(DAY_STRATEGIES), 8)
        self.assertEqual(len(SWING_STRATEGIES), 8)
        for n in DAY_STRATEGIES + SWING_STRATEGIES:
            self.assertTrue(STRATEGIES[n].title_he, n)
        with self.assertRaises(ValueError):
            make_strategy("orb", bogus=1)


if __name__ == "__main__":
    unittest.main()
