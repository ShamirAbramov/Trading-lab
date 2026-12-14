"""Historical Market Replay: point-in-time view, look-ahead audit, as-of experience lookup, journal records."""
import unittest

import _path  # noqa: F401
import numpy as np

from test_strategylab import synth
from tradinglab.replay import clock, engine, experience
from tradinglab.strategylab import features as feat
from tradinglab.strategylab import strategies as st


class View(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = synth("AAA", days=40, seed=3)
        cls.spy = synth("SPY", days=40, seed=4, spikes=False)
        cls.f = feat.build(cls.sd, cls.spy, cls.spy)
        cls.f.pop("quality")
        cls.m1 = st.minute_arrays(cls.sd, cls.f)

    def test_future_is_hidden(self):
        for t in (0, 3, 4, 59, 200, 389):
            fv, mv = clock.view(self.f, self.m1, t)
            clock.check_no_future(fv, mv, t)
            self.assertTrue(np.isfinite(mv["C"][:, t]).all())
            jb = clock.last_bar(t)
            if jb >= 0:
                self.assertTrue(np.isfinite(fv["C5"][:, jb]).all())

    def test_unknown_day_value_refused(self):
        f = dict(self.f)
        f["day_close"] = self.f["C5"][:, -1]
        with self.assertRaises(clock.LookAheadError):
            clock.view(f, self.m1, 10)

    def test_whole_day_quality_is_not_visible(self):
        f = dict(self.f)
        f["quality"] = np.ones(self.sd.n)
        fv, _ = clock.view(f, self.m1, 10)
        self.assertNotIn("quality", fv)
        self.assertIn("quality_sofar", fv)

    def test_event_minute_only_after_it_happened(self):
        f = dict(self.f)
        em = np.full(self.sd.n, -1.0)
        em[5] = 100
        f["earn_min"] = em
        self.assertTrue(np.isnan(clock.view(f, self.m1, 99)[0]["earn_min"][5]))
        self.assertEqual(clock.view(f, self.m1, 100)[0]["earn_min"][5], 100)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sd = synth("AAA", days=45, seed=11)
        cls.spy = synth("SPY", days=45, seed=12, spikes=False)
        # synthetic volumes are small: relax the liquidity rule for the test only
        cls._elig = engine.eligible
        engine.eligible = lambda f, pq, dates, fd=None: (np.isfinite(f["atr_d"]) & np.isfinite(f["atr5"])
                                                          & np.isfinite(f["spy_trend"]))
        cls.res = engine.replay_stock(cls.sd, cls.spy, cls.spy)

    @classmethod
    def tearDownClass(cls):
        engine.eligible = cls._elig

    def test_replay_matches_full_run_when_no_lookahead(self):
        aud = self.res["audit"]
        self.assertGreater(sum(a["both"] for a in aud.values()), 0)
        for s, a in aud.items():
            self.assertEqual((a["moved"], a["full_only"], a["replay_only"]), (0, 0, 0), s)
        self.assertEqual(self.res["tripwire"], 0)

    def test_fill_after_decision(self):
        R = self.res["dec"]
        ok = R["fill"] > 0
        self.assertTrue(ok.any())
        self.assertTrue((R["fill"][ok] == R["t"][ok] + 1).all())
        self.assertTrue((R["xm_fixed2r"][ok] >= R["fill"][ok]).all())

    def test_leaky_strategy_is_caught(self):
        def leaky(f, m1):          # "buy if today closes above the open" - needs the close
            up = f["C5"][:, -1] > f["O5"][:, 0]
            return dict(sig=np.where(up, 9, -1), level=f["O5"][:, 0], stop=f["O5"][:, 0] * 0.98)
        st.BY_ID["leaky"] = dict(id="leaky", side=1, family="opening", fn=leaky)
        try:
            r = engine.replay_stock(self.sd, self.spy, self.spy, sids=["leaky"])
        finally:
            st.BY_ID.pop("leaky")
        a = r["audit"]["leaky"]
        self.assertGreater(a["full_only"], 0)            # the full run "saw" the close; the replay could not
        self.assertEqual(a["replay_only"] + a["moved"] + a["both"], 0)


class Experience(unittest.TestCase):
    def test_future_outcomes_never_used(self):
        X = np.zeros((4, 3), np.float32)
        y = np.array([-1.0, -1.0, 5.0, 5.0])
        day = np.array([1, 1, 2, 3])
        g = np.zeros(4, int)
        knn = experience.AsOfKnn(X, y, day, g)
        m, n = knn.query(X[:1], g[:1], as_of_day=2, k=10)
        self.assertEqual((n[0], m[0]), (2, -1.0))        # day-2 and day-3 outcomes are not known yet
        m, n = knn.query(X[:1], g[:1], as_of_day=1, k=10)
        self.assertEqual(n[0], 0)                        # same-day outcomes are not used either

    def test_filter_walks_forward(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 4)).astype(np.float32)
        y = np.where(X[:, 0] > 0, 1.0, -1.0)
        day = np.repeat(np.arange(30), 10)
        keep, m, n = experience.experience_filter(X, y, day, np.zeros(300, int), k=15, min_n=15)
        self.assertFalse(keep[:20].any())                # nothing known yet in the first days
        late = day >= 20
        self.assertGreater(y[late & keep].mean(), y[late].mean())

    def test_journal_outcome_known_after_event(self):
        rows = [dict(sym="AAA", day=19000, sid="orb5", side=1, t=10, xm=60, ret=0.01, R=0.5, why="target",
                     features=dict(gap=0.05), tags=["ctx_opening"])]
        recs = list(experience.journal_records(rows))
        self.assertEqual([r["kind"] for r in recs], ["trade", "outcome"])
        self.assertGreater(recs[1]["t_known"], recs[0]["t_event"])


if __name__ == "__main__":
    unittest.main()


class OrbSip(unittest.TestCase):
    def test_candidates_use_only_first_candle_and_prior_days(self):
        from tradinglab.replay import policies
        sd = synth("AAA", days=40, seed=5)
        sd.V = sd.V * 1000
        a = policies.orb_sip_candidates(sd)
        sd2 = synth("AAA", days=40, seed=5)
        sd2.V = sd2.V * 1000
        sd2.H[:, 10:] *= 1.5                      # change everything after 09:40 on every day
        sd2.C[:, 10:] *= 1.5
        b = policies.orb_sip_candidates(sd2)
        d = 30                                    # day d's candidate must not change (prior days did change though)
        self.assertEqual(a["side"][d], b["side"][d])
        self.assertEqual(a["level"][d], b["level"][d])

    def test_stop_entry_and_worst_case_same_minute(self):
        from tradinglab.replay import policies
        sd = synth("AAA", days=3, seed=6)
        d = 2
        sd.O[d, :], sd.H[d, :], sd.L[d, :], sd.C[d, :] = 100, 100.1, 99.9, 100
        sd.H[d, 20], sd.L[d, 20] = 101.0, 99.0            # breaks the level and the stop in the same minute
        r = policies.orb_sip_trade(sd, d, 1, 100.5, 2.0)
        self.assertEqual((r["fill"], r["exit"], r["why"]), (20, 20, "stop"))
        self.assertLess(r["ret"], 0)


class Invariance(unittest.TestCase):
    def test_future_noise_changes_nothing(self):
        sd = synth("AAA", days=60, seed=21)
        spy = synth("SPY", days=60, seed=22, spikes=False)
        old = engine.eligible
        engine.eligible = lambda f, pq, dates, fd=None: (np.isfinite(f["atr_d"]) & np.isfinite(f["atr5"])
                                                          & np.isfinite(f["spy_trend"]) & (dates >= fd if fd is not None else True))
        try:
            r = engine.invariance_check(sd, spy, spy, ["orb5", "hod_break", "vol_break", "bull_flag"], n=6)
        finally:
            engine.eligible = old
        self.assertEqual(r["checked"], 6)
        self.assertEqual(r["changed"], 0)
