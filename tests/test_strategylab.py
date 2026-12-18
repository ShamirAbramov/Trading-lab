"""Strategy lab: no look-ahead (truncation tests), execution rules, stats, registry."""
import unittest

import _path  # noqa: F401
import numpy as np

from tradinglab.strategylab import data as sdata
from tradinglab.strategylab import execution as ex
from tradinglab.strategylab import features as feat
from tradinglab.strategylab import phase as ph
from tradinglab.strategylab import strategies as st


def synth(symbol="AAA", days=60, seed=1, drift=0.0, vol=0.0012, start=50.0, spikes=True):
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64("2024-01-02"), np.datetime64("2024-01-02") + np.timedelta64(days * 2, "D"))
    dates = np.array([d for d in dates if (d.astype("datetime64[D]").view("int64") - 4) % 7 < 5][:days])
    rows_m, rows_d, o, h, l, c, v = [], [], [], [], [], [], []
    px = start
    for k, d in enumerate(dates):
        px *= 1 + rng.normal(0, 0.02) + (rng.choice([-0.06, 0.06]) if spikes and rng.random() < 0.2 else 0)
        dd = drift + (rng.choice([-1, 1]) * 0.0004 if spikes and rng.random() < 0.4 else 0.0)
        turn = int(rng.integers(30, 300))
        for m in list(range(240, 570, 7)) + list(range(570, 960)):
            r = rng.normal(dd if m - 570 < turn else -dd, vol)
            if spikes and m >= 570 and rng.random() < 0.004:
                r += rng.choice([-1, 1]) * 0.01
            op = px
            px = max(1.0, px * (1 + r))
            hi = max(op, px) * (1 + abs(rng.normal(0, vol / 2)))
            lo = min(op, px) * (1 - abs(rng.normal(0, vol / 2)))
            vv = float(rng.integers(1000, 5000)) * (3 if m < 600 else 1) * (0.1 if m < 570 else 1) * (1 + 400 * abs(r))
            rows_m.append(m)
            rows_d.append(d)
            o.append(op)
            h.append(hi)
            l.append(lo)
            c.append(px)
            v.append(vv)
    return sdata.from_minutes(symbol, np.array(rows_m), np.array(rows_d, dtype="datetime64[D]"), o, h, l, c, v,
                              source="synthetic", adjust=False)


def truncate(sd, d0, m0, seed=99):
    """Copy of sd that ends at day d0 minute m0; everything after is replaced with noise."""
    rng = np.random.default_rng(seed)
    t = sdata.StockDays(sd.symbol, sd.dates[:d0 + 1].copy(), *(getattr(sd, k)[:d0 + 1].copy() for k in "OHLCV"),
                        sd.pm_high[:d0 + 1].copy(), sd.pm_vol[:d0 + 1].copy(), sd.pm_last[:d0 + 1].copy(),
                        sd.quality[:d0 + 1].copy(), opening_complete=sd.opening_complete[:d0 + 1].copy())
    for k in "OHLC":
        a = getattr(t, k)
        a[d0, m0 + 1:] = a[d0, m0] * (1 + rng.normal(0, 0.05, a.shape[1] - m0 - 1))
    t.H[d0] = np.maximum.reduce([t.H[d0], t.O[d0], t.C[d0]])
    t.L[d0] = np.minimum.reduce([t.L[d0], t.O[d0], t.C[d0]])
    t.V[d0, m0 + 1:] = rng.integers(1, 10 ** 6, t.V.shape[1] - m0 - 1)
    return t


class LookAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = synth("AAA", 50, seed=3)
        cls.spy = synth("SPY", 50, seed=4, vol=0.0005, spikes=False)
        cls.qqq = synth("QQQ", 50, seed=5, vol=0.0006, spikes=False)

    def _feat(self, sd):
        return feat.build(sd, self.spy, self.qqq)

    def test_features_truncation(self):
        full = self._feat(self.sd)
        for d0, m0 in ((30, 64), (41, 4), (45, 300), (25, 389)):
            j0 = (m0 + 1) // 5 - 1                       # last 5m bar fully closed by minute m0
            tr = self._feat(truncate(self.sd, d0, m0))
            for k, a in full.items():
                b = tr[k]
                if a.ndim == 1:
                    np.testing.assert_allclose(a[:d0 + 1], b[:d0 + 1], equal_nan=True, err_msg=k)
                elif a.shape[1] == 78:
                    np.testing.assert_allclose(a[:d0], b[:d0], equal_nan=True, err_msg=k)
                    if j0 >= 0:
                        np.testing.assert_allclose(a[d0, :j0 + 1], b[d0, :j0 + 1], equal_nan=True, err_msg=k)
                else:
                    np.testing.assert_allclose(a[:d0], b[:d0], equal_nan=True, err_msg=k)
                    np.testing.assert_allclose(a[d0, :m0 + 1], b[d0, :m0 + 1], equal_nan=True, err_msg=k)

    def test_strategies_and_phase_truncation(self):
        full = self._feat(self.sd)
        sig_full = st.run_all(full, st.minute_arrays(self.sd, full))
        ph_full = ph.classify(full)
        fired = sum(int((s["sig"] >= 0).sum()) for s in sig_full.values())
        self.assertGreater(fired, 10)
        for d0, m0 in ((30, 64), (41, 154), (45, 300), (20, 29)):
            j0 = (m0 + 1) // 5 - 1
            t = truncate(self.sd, d0, m0)
            ft = self._feat(t)
            sig_t = st.run_all(ft, st.minute_arrays(t, ft))
            for sid in sig_full:
                a, b = sig_full[sid], sig_t[sid]
                np.testing.assert_array_equal(a["sig"][:d0], b["sig"][:d0], err_msg=sid)
                # day d0: a signal at or before the cut must be identical; none may appear that the full run lacks
                if a["sig"][d0] >= 0 and a["sig"][d0] <= m0:
                    self.assertEqual(a["sig"][d0], b["sig"][d0], sid)
                    np.testing.assert_allclose(a["stop"][d0], b["stop"][d0], err_msg=sid)
                if b["sig"][d0] >= 0 and b["sig"][d0] <= m0:
                    self.assertEqual(a["sig"][d0], b["sig"][d0], sid)
            pt = ph.classify(ft)
            np.testing.assert_array_equal(ph_full[:d0], pt[:d0])
            if j0 >= 0:
                np.testing.assert_array_equal(ph_full[d0, :j0 + 1], pt[d0, :j0 + 1])

    def test_first_signal_equals_minute_by_minute_replay(self):
        """For every strategy and day, the full-day signal is the first minute a point-in-time run sees one."""
        sd = synth("BBB", 60, seed=11)
        full = self._feat(sd)
        sig_full = st.run_all(full, st.minute_arrays(sd, full))
        for d0 in range(25, 60, 7):
            firsts = {}
            for m0 in range(4, 390, 5):
                t = truncate(sd, d0, m0)
                ft = self._feat(t)
                for sid, s in st.run_all(ft, st.minute_arrays(t, ft)).items():
                    if sid not in firsts and 0 <= s["sig"][d0] <= m0:
                        firsts[sid] = int(s["sig"][d0])
            for sid, s in sig_full.items():
                if s["sig"][d0] >= 0 and s["sig"][d0] % 5 == 4:
                    self.assertEqual(firsts.get(sid), int(s["sig"][d0]), (sid, d0))

    def test_missing_premarket_blocks_gap_go(self):
        f = self._feat(self.sd)
        f2 = dict(f)
        f2["pm_high"] = np.full_like(f["pm_high"], np.nan)
        f2["gap"] = np.full_like(f["gap"], 0.10)
        out = st.gap_go(f2, st.minute_arrays(self.sd, f2))
        self.assertTrue((out["sig"] < 0).all())

    def test_registry_complete(self):
        ids = [s["id"] for s in st.SPECS]
        self.assertEqual(len(ids), len(set(ids)))
        for s in st.SPECS:
            self.assertIn(s["family"], ("opening", "intraday", "reversal"))
            self.assertIn(s["side"], (1, -1))
            self.assertTrue(s["rule"] and s["he"])


def flat_day(price=100.0):
    O = np.full((1, 390), price)
    return dict(O=O.copy(), H=O.copy() * 1.0001, L=O.copy() * 0.9999, C=O.copy(), V=np.full((1, 390), 1000.0))


def g_from(m, side=1):
    f = dict(C5=m["C"][:, 4::5], H5=m["H"].reshape(1, 78, 5).max(2), L5=m["L"].reshape(1, 78, 5).min(2),
             vwap5=m["C"][:, 4::5], ema9=m["C"][:, 4::5], rvol_bar=np.ones((1, 78)), rs=np.zeros((1, 78)),
             atr5=np.array([0.2]), atr_d=np.array([2.0]))
    return ex.gather(m, f, np.array([0]), np.array([side]))


class Execution(unittest.TestCase):
    def test_fill_next_minute_with_slippage(self):
        m = flat_day()
        m["O"][0, 101] = 101.0
        g = g_from(m)
        r = ex.simulate(g, np.array([101]), np.array([99.0]), np.array([100.0]), "fixed2r")
        self.assertAlmostEqual(r["entry"][0], 101.0 * (1 + ex.SLIP))
        self.assertEqual(r["fill_min"][0], 101)

    def test_stop_before_target_same_minute(self):
        m = flat_day()
        m["H"][0, 120] = 110.0
        m["L"][0, 120] = 90.0
        g = g_from(m)
        r = ex.simulate(g, np.array([100]), np.array([99.0]), np.array([100.0]), "fixed2r")
        self.assertEqual(r["reason"][0], "stop")
        self.assertEqual(r["exit_min"][0], 120)

    def test_gap_through_stop_fills_at_open(self):
        m = flat_day()
        m["O"][0, 150] = 97.0
        m["L"][0, 150] = 96.5
        m["H"][0, 150] = 97.2
        m["C"][0, 150] = 97.0
        g = g_from(m)
        r = ex.simulate(g, np.array([100]), np.array([99.0]), np.array([100.0]), "fixed2r")
        self.assertEqual(r["reason"][0], "stop")
        self.assertAlmostEqual(r["ret"][0], (97.0 * (1 - ex.SLIP) - r["entry"][0]) / r["entry"][0])

    def test_target_and_eod(self):
        m = flat_day()
        m["H"][0, 200] = 103.0
        r = ex.simulate(g_from(m), np.array([100]), np.array([99.0]), np.array([100.0]), "fixed2r")
        self.assertEqual(r["reason"][0], "target")
        r2 = ex.simulate(g_from(flat_day()), np.array([100]), np.array([99.0]), np.array([100.0]), "fixed2r")
        self.assertEqual(r2["reason"][0], "eod")
        self.assertEqual(r2["exit_min"][0], ex.EOD)

    def test_short_mirror_of_long(self):
        rng = np.random.default_rng(7)
        m = flat_day()
        p = 100 * np.cumprod(1 + rng.normal(0, 0.002, 390))
        m["O"][0] = p
        m["C"][0] = p * (1 + rng.normal(0, 0.0005, 390))
        m["H"][0] = np.maximum(m["O"][0], m["C"][0]) * 1.001
        m["L"][0] = np.minimum(m["O"][0], m["C"][0]) * 0.999
        # mirror: a price path reflected around 200 (so a long on one = a short on the other in returns sign)
        r_long = ex.simulate(g_from(m, 1), np.array([60]), np.array([m["L"][0, 59] * 0.99]), np.array([p[59]]), "trail")
        neg = dict(O=-m["O"], C=-m["C"], H=-m["L"], L=-m["H"], V=m["V"])
        gs = ex.gather(neg, dict(C5=neg["C"][:, 4::5], H5=neg["H"].reshape(1, 78, 5).max(2),
                                 L5=neg["L"].reshape(1, 78, 5).min(2), vwap5=neg["C"][:, 4::5], ema9=neg["C"][:, 4::5],
                                 rvol_bar=np.ones((1, 78)), rs=np.zeros((1, 78)), atr5=np.array([0.2]),
                                 atr_d=np.array([2.0])), np.array([0]), np.array([-1]))
        r_short = ex.simulate(gs, np.array([60]), np.array([m["L"][0, 59] * 0.99]), np.array([p[59]]), "trail")
        self.assertAlmostEqual(r_long["ret"][0], r_short["ret"][0], places=10)
        self.assertEqual(r_long["exit_min"][0], r_short["exit_min"][0])

    def test_stop_never_moves_away(self):
        rng = np.random.default_rng(11)
        for name in ex.EXITS:
            m = flat_day()
            p = 100 * np.cumprod(1 + rng.normal(0.0002, 0.003, 390))
            m["O"][0] = p
            m["C"][0] = p
            m["H"][0] = p * 1.002
            m["L"][0] = p * 0.998
            n = 20
            fills = rng.integers(10, 300, n)
            g = ex.gather(dict(m, O=np.repeat(m["O"], n, 0), H=np.repeat(m["H"], n, 0), L=np.repeat(m["L"], n, 0),
                               C=np.repeat(m["C"], n, 0)) | {"V": np.repeat(m["V"], n, 0)},
                          dict(C5=m["C"][:, 4::5], H5=m["H"].reshape(1, 78, 5).max(2), L5=m["L"].reshape(1, 78, 5).min(2),
                               vwap5=m["C"][:, 4::5] * 0.99, ema9=m["C"][:, 4::5], rvol_bar=np.ones((1, 78)),
                               rs=np.zeros((1, 78)), atr5=np.array([0.2]), atr_d=np.array([2.0])),
                          np.zeros(n, int), np.ones(n, int))
            stop = p[fills - 1] * 0.99
            r = ex.simulate(g, fills, stop, p[fills - 1], name)
            ok = r["valid"]
            self.assertTrue((r["stop_final"][ok] >= r["stop0"][ok] - 1e-12).all(), name)
            self.assertTrue((r["exit_min"][ok] >= r["fill_min"][ok]).all(), name)

    def test_delayed_entry_cancelled_when_stop_touched(self):
        m = flat_day()
        sig = 64                                         # 5m bar 12 closes at minute 64
        m["L"][0, 67] = 98.0                             # stop 99 touched in the next bar
        m["C"][0, 69] = 100.5
        g = g_from(m)
        f = ex.entry_fill(g, np.array([sig]), np.array([100.2]), np.array([99.0]), "pullback")
        self.assertEqual(f[0], -1)

    def test_no_fill_after_1530(self):
        g = g_from(flat_day())
        f = ex.entry_fill(g, np.array([ex.LAST_FILL + 3]), np.array([100.0]), np.array([99.0]), "break")
        self.assertEqual(f[0], -1)


if __name__ == "__main__":
    unittest.main()


class Registry(unittest.TestCase):
    def setUp(self):
        from tradinglab.strategylab import registry as rg
        self.rg = rg
        self.reg = rg.empty()
        rg.ensure(self.reg, "orb5", "rule A", {"k": 5}, he="x", family="opening", now="t0")

    def good(self, **kw):
        d = dict(n=500, exp_r=0.1, ci_lo=0.02, ci_hi=0.2, fee30=0.05, h1=0.08, h2=0.12, p_fdr=0.03, p=0.01)
        d.update(kw)
        return d

    def test_gates(self):
        rg, reg = self.rg, self.reg
        self.assertEqual(rg.apply_research(reg, "orb5", self.good(ci_lo=-0.01), None), "rejected")
        self.assertEqual(rg.apply_research(reg, "orb5", self.good(n=100), None), "research")
        self.assertEqual(rg.apply_research(reg, "orb5", self.good(), dict(n=80, exp_r=-0.02, p=0.6)), "historical")
        self.assertEqual(rg.apply_research(reg, "orb5", self.good(), dict(n=80, exp_r=0.05, p=0.04)), "independent")
        self.assertEqual(rg.apply_virtual(reg, "orb5", [0.1] * 10), "virtual")
        self.assertEqual(rg.apply_virtual(reg, "orb5", [0.1, -0.05] * 25), "evaluation")
        self.assertEqual(rg.apply_virtual(reg, "orb5", [0.3, -0.1] * 60), "approved")
        self.assertEqual(rg.apply_virtual(reg, "orb5", [0.3, -0.1] * 60 + [-1.0] * 40), "research")
        self.assertTrue(any(h["to_stage"] == "research" for h in reg["history"]))

    def test_new_rule_is_new_version_and_rollback(self):
        rg, reg = self.rg, self.reg
        v1 = reg["strategies"]["orb5"]["current"]
        rg.apply_research(reg, "orb5", self.good(), dict(n=80, exp_r=0.05, p=0.04))
        rg.ensure(reg, "orb5", "rule B", {"k": 5})
        v2 = reg["strategies"]["orb5"]["current"]
        self.assertNotEqual(v1, v2)
        self.assertEqual(reg["strategies"]["orb5"]["versions"][v2]["stage"], "research")
        self.assertEqual(rg.rollback(reg, "orb5"), v1)
        self.assertEqual(reg["strategies"]["orb5"]["versions"][v1]["stage"], "independent")
        self.assertEqual(rg.active(reg, ("independent",)), {"orb5": v1})


class Track(unittest.TestCase):
    def test_live_bars_give_same_signals_as_research(self):
        from datetime import datetime, timedelta, timezone
        from tradinglab.core import calendar as cal
        from tradinglab.strategylab import track

        class Bar:
            def __init__(self, t, o, h, l, c, v):
                self.time, self.open, self.high, self.low, self.close, self.volume = t, o, h, l, c, v

        def to_bars(sd, step):
            out = []
            for i, d in enumerate(sd.dates.astype(object)):
                for m in range(0, 390, step):
                    et = datetime(d.year, d.month, d.day, 9, 30, tzinfo=cal.ET) + timedelta(minutes=m)
                    sl = slice(m, m + step)
                    out.append(Bar(et.astimezone(timezone.utc), sd.O[i, m], sd.H[i, sl].max(), sd.L[i, sl].min(),
                                   sd.C[i, m + step - 1], sd.V[i, sl].sum()))
            return out

        sd = synth("AAA", 40, seed=21)
        sd.V *= 3000
        spy = synth("SPY", 40, seed=4, vol=.0005, spikes=False)
        qqq = synth("QQQ", 40, seed=5, vol=.0006, spikes=False)
        day = sd.dates[-1].astype(object)
        lv = track.from_bars("AAA", to_bars(sd, 5), to_bars(sd, 1), day)
        np.testing.assert_allclose(lv.C[-1], sd.C[-1])
        f_res, f_live = feat.build(sd, spy, qqq), feat.build(lv, spy, qqq)
        for k in ("C5", "H5", "L5", "V5", "rvol_cum", "rvol_bar", "z_move", "atr5", "atr_d", "adv20", "hod_prev"):
            np.testing.assert_allclose(f_res[k][-1], f_live[k][-1], rtol=1e-9, equal_nan=True, err_msg=k)
        s_res = st.run_all(f_res, st.minute_arrays(sd, f_res))
        s_live = st.run_all(f_live, st.minute_arrays(lv, f_live))
        for sid in s_res:
            self.assertEqual(s_res[sid]["sig"][-1], s_live[sid]["sig"][-1], sid)


class TrackRun(unittest.TestCase):
    def test_run_writes_day_and_summary(self):
        import json
        import os
        import tempfile
        from datetime import datetime, timedelta, timezone
        from types import SimpleNamespace
        from tradinglab.core import calendar as cal
        from tradinglab.strategylab import report, track

        class Bar:
            def __init__(self, t, o, h, l, c, v):
                self.time, self.open, self.high, self.low, self.close, self.volume = t, o, h, l, c, v

        cache = {}

        def bars(sym, step):
            if sym not in cache:
                sd = synth(sym, 40, seed=sum(map(ord, sym)), vol=.0005 if sym in ("SPY", "QQQ") else .0012,
                           spikes=sym not in ("SPY", "QQQ"))
                sd.V *= 3000
                cache[sym] = sd
            sd = cache[sym]
            out = []
            for i, d in enumerate(sd.dates.astype(object)):
                for m in range(0, 390, step):
                    et = datetime(d.year, d.month, d.day, 9, 30, tzinfo=cal.ET) + timedelta(minutes=m)
                    sl = slice(m, m + step)
                    out.append(Bar(et.astimezone(timezone.utc), sd.O[i, m], sd.H[i, sl].max(), sd.L[i, sl].min(),
                                   sd.C[i, m + step - 1], sd.V[i, sl].sum()))
            return out
        yp = SimpleNamespace(intraday=lambda sym, iv, days: SimpleNamespace(bars=bars(sym, 1 if iv == "1m" else 5)))
        day = synth("SPY", 40, seed=sum(map(ord, "SPY")), vol=.0005, spikes=False).dates[-1].astype(object)
        with tempfile.TemporaryDirectory() as home:
            r = track.run(home, yp, day, ["AAA", "BBB", "CCC"], "2026-12-14T21:45:00+00:00", budget_sec=0)
            self.assertEqual(r.get("partial"), 1)                     # time budget: one symbol per pass here
            r = track.run(home, yp, day, ["AAA", "BBB", "CCC"], "2026-12-14T21:47:00+00:00", budget_sec=0)
            self.assertEqual(r.get("partial"), 2)
            r = track.run(home, yp, day, ["AAA", "BBB", "CCC"], "2026-12-14T21:49:00+00:00")
            self.assertNotIn("skipped", r)
            self.assertNotIn("partial", r)
            doc = json.load(open(os.path.join(home, "strategy_track", f"{day.isoformat()}.json")))
            self.assertEqual(doc["day"], day.isoformat())
            again = track.run(home, yp, day, ["AAA"], "2026-12-14T21:50:00+00:00")
            summ = json.load(open(os.path.join(home, "strategy_track.json")))
            self.assertEqual(summ["days"], [day.isoformat()])          # a second run the same day is not double counted
            self.assertIsNotNone(again)
            report.add_forward(home)
            acc = json.load(open(os.path.join(home, "strategy_accounts.json")))
            self.assertEqual(acc["accounts"]["B"]["equity"], 20000.0)  # no strategy qualified -> no trade


class TrackBudget(unittest.TestCase):
    def test_partial_progress_and_attempt_cap(self):
        import os
        import tempfile
        from datetime import date
        from types import SimpleNamespace
        from tradinglab.strategylab import track

        def boom(sym, iv, days):
            raise RuntimeError("no data")
        yp = SimpleNamespace(intraday=boom)
        with tempfile.TemporaryDirectory() as home:
            for k in range(5):
                r = track.run(home, yp, date(2026, 12, 14), ["AAA"], "x", max_attempts=6)
                self.assertEqual(r.get("skipped"), "no SPY/QQQ bars")
            r = track.run(home, yp, date(2026, 12, 14), ["AAA"], "x", max_attempts=6)
            self.assertNotIn("skipped", r)                        # 6th pass closes the day, no retry all night
            self.assertTrue(os.path.exists(os.path.join(home, "strategy_track", "2026-12-14.json")))
            self.assertFalse(os.path.exists(os.path.join(home, "strategy_track", "2026-12-14.partial.json")))
