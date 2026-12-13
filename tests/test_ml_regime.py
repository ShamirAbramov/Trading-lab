"""Regime layer and meta-judge (shadow): regimes use only data before the day, the walk-forward test credits a real
regime effect, and the meta-judge waits until it has enough real results."""
import random
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import agents, ml_regime
from tradinglab.core.bars import Bar

UTC = timezone.utc


def market(n=1500, seed=5):
    r = random.Random(seed)
    base = datetime(2020, 1, 1, 21, tzinfo=UTC)
    spy, vix, p = [], {}, 300.0
    for i in range(n):
        t = base + timedelta(days=i)
        p *= 1 + r.gauss(0.0003, 0.01)
        spy.append(Bar(t, p, p, p, p, 1))
        vix[t.date()] = 12 + 18 * abs(r.gauss(0, 0.6))
    return vix, spy


class RegimeTest(unittest.TestCase):
    def test_judge_sees_regime_only_if_it_passed(self):
        import json
        import os
        import tempfile
        from test_agents import NOW, fake, home_with_signals
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            for passed in (False, True):
                calls = []
                llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None)
                c = next(x for x in agents.candidates(d, NOW) if x["market"] == "tase")
                reg = dict(regime="fear|down", regime_he="x", past_trades=419, past_avg_pct=-0.25, score=-0.23,
                           passed_its_test=passed)
                rv = agents.review(llm, d, c, reg=reg)
                self.assertEqual("Market regime" in calls[-1][2], passed)
                self.assertEqual(rv["regime"]["name"], "fear|down")     # always recorded for the meta-judge


    def test_no_lookahead(self):
        vix, spy = market()
        d = spy[600].time.date()
        a = ml_regime.regime_on(vix, spy, d)
        vix2 = dict(vix)
        vix2[d] = 99.0                                                  # the day itself and later change nothing
        self.assertEqual(a, ml_regime.regime_on(vix2, spy[:601], d))

    def test_real_regime_effect_is_found(self):
        vix, spy = market()
        r = random.Random(1)
        rows = []
        for b in spy[60:]:
            d = b.time.date() + timedelta(days=1)
            reg = ml_regime.regime_on(vix, spy, d)
            if not reg:
                continue
            edge = 0.5 if reg.startswith("fear") else -0.2           # the gap trade works on fearful days only
            rows.append(dict(day=d.isoformat(), ret=edge + r.gauss(0, 1.0)))
        doc = ml_regime.build(rows, vix, spy, datetime(2026, 1, 1, tzinfo=UTC))
        wf = doc["walk_forward"]
        self.assertTrue(doc["active"])
        self.assertGreater(wf["kept_avg"], wf["all_avg"])
        self.assertGreater(wf["quarters_top_beat"], wf["quarters"] / 2)

    def test_meta_judge_waits_then_learns(self):
        rv = {}
        r = random.Random(2)
        for i in range(40):
            rv[f"k{i}"] = dict(signal_time=f"2026-12-{1 + i % 28:02d}T08:{i % 60:02d}", ret_pct=1.0, verdict="approve",
                               reports={"technical": dict(stance="bull", confidence=60)})
        self.assertEqual(agents.stacker(rv)["status"], "waiting for results")
        for i in range(40, 200):
            good = r.random() < 0.5
            rv[f"k{i}"] = dict(signal_time=f"2027-0{1 + i % 9}-{1 + i % 28:02d}T08:00", ret_pct=1.0 if good else -1.0,
                               verdict="approve", confidence=60,
                               reports={"risk": dict(stance="bull" if good else "bear", confidence=70),
                                        "news": dict(stance=r.choice(["bull", "bear"]), confidence=50)})
        st = agents.stacker(rv)
        self.assertEqual(st["status"], "tested")
        self.assertTrue(st["active"])                                   # the risk analyst was always right
        self.assertGreater(st["weights"]["risk"], abs(st["weights"]["news"]))


if __name__ == "__main__":
    unittest.main()
