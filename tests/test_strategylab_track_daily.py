"""After-close forward record of the daily-bar rules: signals written, resolved later, indices recorded."""
import os
import sys
import tempfile
import unittest
import zlib
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.bars import Bar, Series  # noqa: E402
from tradinglab.core.io import read_json  # noqa: E402
from tradinglab.strategylab import swing, track_daily  # noqa: E402

ET = ZoneInfo("America/New_York")


class FakeDaily:
    """Deterministic daily bars per symbol; `upto` limits what the provider knows (like a live day)."""

    def __init__(self, upto: date):
        self.upto = upto

    def daily(self, sym, start, end):
        rng = np.random.default_rng(zlib.crc32(sym.encode()) % 1000)
        days = np.busday_offset(np.datetime64("2023-01-02"), np.arange(800))
        c = 40 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, 800)))
        o = c * np.exp(rng.normal(0, 0.02, 800))
        h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
        v = rng.integers(800_000, 3_000_000, 800).astype(float)
        bars = []
        for i, d in enumerate(days):
            dd = d.astype(object)
            if dd > self.upto or dd < start:
                continue
            bars.append(Bar(datetime(dd.year, dd.month, dd.day, tzinfo=ET), o[i], h[i], l[i], c[i], v[i]))
        return Series(sym, "1d", bars, source="fake")


class TrackDaily(unittest.TestCase):
    def test_signals_then_resolution(self):
        syms = [f"S{i}" for i in range(25)]
        with tempfile.TemporaryDirectory() as home:
            days = [np.busday_offset(np.datetime64("2023-01-02"), k).astype(object) for k in range(600, 640)]
            sig_total = 0
            for d in days:
                r = track_daily.run(home, FakeDaily(d), d, syms, f"{d}T22:00:00+00:00", budget_sec=1e9)
                sig_total += r["new_signals"]
                self.assertEqual(track_daily.run(home, FakeDaily(d), d, syms, "x")["skipped"], "done today")
            summ = read_json(os.path.join(home, "strategy_track_daily.json"))
            self.assertGreater(sig_total, 0)
            closed = sum(x["n"] for x in summ["by_rule"].values())
            self.assertGreater(closed, 0)
            # every closed record matches the research resolution on the same bars
            last = read_json(os.path.join(home, "strategy_track_daily", f"{days[-1]}.json"))
            for t in last["closed"][:20]:
                b = track_daily.arrays(FakeDaily(days[-1]).daily(t["symbol"], days[-1] - timedelta(days=500),
                                                                  days[-1]).bars, days[-1])
                f = int(np.searchsorted(b["d"], np.datetime64(t["signal_day"]), side="right"))
                r = swing.resolve(b["o"], b["h"], b["l"], b["c"], f, t["atr"], t["exit"])
                self.assertAlmostEqual(r["ret"], t["ret"], places=4)
            self.assertIn("^TA125.TA", summ["indices"])

    def test_monthly_momentum_record(self):
        syms = [f"S{i}" for i in range(30)]
        with tempfile.TemporaryDirectory() as home:
            days = [np.busday_offset(np.datetime64("2023-01-02"), k).astype(object) for k in range(560, 640)]
            for d in days:
                track_daily.run(home, FakeDaily(d), d, syms, f"{d}T22:00:00+00:00", budget_sec=1e9)
            mom = read_json(os.path.join(home, "strategy_track_daily.json"))["momentum"]
            self.assertEqual(len(mom["open"]["symbols"]), 20)
            self.assertGreaterEqual(len(mom["months"]), 2)
            ends = [m["closed"] for m in mom["months"]]
            for e in ends:                               # recorded on month ends only
                nxt = np.busday_offset(np.datetime64(e), 1, roll="forward")
                self.assertNotEqual(nxt.astype("datetime64[M]"), np.datetime64(e, "M"))

    def test_stale_bars_give_no_new_signal(self):
        with tempfile.TemporaryDirectory() as home:
            d = np.busday_offset(np.datetime64("2023-01-02"), 620).astype(object)
            r = track_daily.run(home, FakeDaily(d - timedelta(days=7)), d, ["S1", "S2"], "x", budget_sec=1e9)
            self.assertEqual(r["new_signals"], 0)


if __name__ == "__main__":
    unittest.main()
