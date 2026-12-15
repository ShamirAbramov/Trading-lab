"""Pre-merge checks R1, R2, R4 (Trading-lab-collab#1 / docs/INTEGRATION_PLAN.md), on the AI brain.

R1  the desk's facts about a signal come only from what existed at the signal time: late radar facts, breadth or
    forecasts written after it, filings and flags dated that day, and model data after the signal are left out.
R2  AI vs rules is policy against policy (same signals, same capital, skip = cash), in weekly blocks.
R4  a signal's identity does not depend on its position in a list: ingesting A, then [B, A], then [A] keeps ids
    stable and attaches each outcome to its own signal.
"""
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab import agents
from tradinglab.brain import evaluate, ingest, memory
from tradinglab.brain.pit import PointInTime
from tradinglab.core.bars import Bar, Series
from tradinglab.core.io import write_json

SIG = "2026-12-14T14:35:00+00:00"


class R1(unittest.TestCase):
    def _home(self, d, late):
        write_json(os.path.join(d, "breadth.json"), dict(updated="2026-12-14T14:45:00+00:00" if late else "2026-12-14T13:00:00+00:00",
                                                         above50_pct=99))
        write_json(os.path.join(d, "forecasts.json"), dict(stocks=dict(TEST=dict(
            updated="2026-12-14T14:45:00+00:00" if late else "2026-12-14T09:00:00+00:00", lines=["upgrade"]))))

    def facts(self, d, news=None):
        c = dict(market="us", symbol="TEST", side="long", signal_time=SIG, day="2026-12-14", key="k",
                 setup=dict(price=10.0, stop=9.8, target=10.4, score=80))
        return agents.facts(d, c, news_fn=(lambda s: news) if news else None)

    def test_late_breadth_and_forecast_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            self._home(d, late=False)
            early = self.facts(d)
            self._home(d, late=True)
            late = self.facts(d)
            self.assertEqual(early["market"]["above50_pct"], 99)
            self.assertIsNone(late["market"].get("above50_pct"))
            self.assertEqual(early["fundamental"]["lines"], ["upgrade"])
            self.assertEqual(late["fundamental"]["lines"], [])

    def test_news_filings_and_flags_before_the_signal_only(self):
        news = S(headlines=[dict(title="old", time="2026-12-14T12:00:00+00:00"), dict(title="later", time="2026-12-14T15:00:00+00:00"),
                            dict(title="undated")],
                 filings=[dict(form="8-K", filed="2026-12-13"), dict(form="424B5", filed="2026-12-14")],
                 flags=[dict(key="dilution_risk", he="דילול", date="2026-12-14"), dict(key="late_filing", he="איחור", date="2026-12-10"),
                        dict(key="negative_news", he="שלילי", date=None), dict(key="earnings_soon", he="דוח", date="2026-12-16")],
                 earnings_date="2026-12-16")
        with tempfile.TemporaryDirectory() as d:
            f = self.facts(d, news)["news"]
        self.assertEqual(f["headlines"], ["old"])
        self.assertEqual(f["sec_filings"], ["8-K 2026-12-13"])
        self.assertEqual(f["risk_flags"], ["איחור", "דוח"])

    def test_models_cannot_read_bars_after_the_signal(self):
        t0 = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)

        class P:
            def intraday(self, sym, interval="5m", days=2):
                return Series(sym, "5m", [Bar(t0 + timedelta(minutes=5 * i), 10, 10.1, 9.9, 10, 100) for i in range(10)])

            def daily(self, sym, start=None, end=None):
                return Series(sym, "1d", [Bar(datetime(2026, 12, 10 + i, tzinfo=timezone.utc), 10, 10, 10, 10, 1) for i in range(6)])
        p = PointInTime(P(), SIG)
        self.assertEqual(len(p.intraday("X", "5m").bars), 1)           # 14:30 bar closed at 14:35; 14:35 bar not
        self.assertEqual([b.time.day for b in p.daily("X").bars], [10, 11, 12, 13])


class R2(unittest.TestCase):
    def cases(self, weeks, ai_edge, seed=4):
        out = []
        t0 = datetime(2026, 1, 5, 15, tzinfo=timezone.utc)
        import random
        rnd = random.Random(seed)
        for w in range(weeks):
            for k in range(3):
                r = rnd.choice([1.0, -1.0])
                good = r > 0 if ai_edge else rnd.random() < 0.5
                out.append(dict(key=f"{w}-{k}", t_event=(t0 + timedelta(weeks=w, hours=k)).isoformat(),
                                agents=dict(judge=dict(stance="bull" if good else "bear")), context={}, result=dict(ret_pct=r)))
        return out

    def test_policy_vs_policy_with_cash_on_skip(self):
        p = evaluate.paired_policy(self.cases(30, True))
        self.assertEqual(p["weeks"], 30)
        self.assertEqual(p["verdict"], "ai_better")
        self.assertGreater(p["ai_total_pct"], p["rules_total_pct"])

    def test_few_weeks_prove_nothing_and_coin_is_not_better(self):
        self.assertEqual(evaluate.paired_policy(self.cases(8, True))["verdict"], "not_proven")
        # a coin-flip AI is called better only by chance: at most ~5% of seeds (one account per book since 15.12)
        wrong = sum(evaluate.paired_policy(self.cases(30, False, seed))["verdict"] == "ai_better" for seed in range(60))
        self.assertLessEqual(wrong, 5)


class R4(unittest.TestCase):
    def radar(self, d, sigs):
        os.makedirs(os.path.join(d, "signals"), exist_ok=True)
        write_json(os.path.join(d, "signals", "track_radar.json"), dict(signals=sigs))

    def test_ids_do_not_depend_on_list_order(self):
        A = dict(symbol="X", strategy="radar_b", signal_time="2026-12-14T15:10:00+00:00", ref_price=10, stop=9.9, target=10.2,
                 score=70, status="closed", ret_final=1.5, exit_time="2026-12-14T15:40:00+00:00")
        B = dict(symbol="X", strategy="radar_b", signal_time="2026-12-14T14:40:00+00:00", ref_price=10, stop=9.9, target=10.2,
                 score=60, status="closed", ret_final=-0.8, exit_time="2026-12-14T14:55:00+00:00")
        with tempfile.TemporaryDirectory() as d:
            self.radar(d, [A])
            ingest.run(d, log=lambda *a: None)
            self.radar(d, [B, A])                                    # an earlier signal shows up later
            ingest.run(d, log=lambda *a: None)
            self.radar(d, [A])
            ingest.run(d, log=lambda *a: None)
            cs = {c["key"]: c for c in memory.cases(d)}
            ka, kb = ingest.radar_key("X", "radar_b", A["signal_time"]), ingest.radar_key("X", "radar_b", B["signal_time"])
            self.assertEqual(set(cs), {ka, kb})
            self.assertEqual(cs[ka]["result"]["ret_pct"], 1.5)
            self.assertEqual(cs[kb]["result"]["ret_pct"], -0.8)
            self.assertEqual(cs[ka]["features"]["score"], 70.0)

    def test_review_joins_its_own_signal(self):
        with tempfile.TemporaryDirectory() as d:
            st = "2026-12-14T15:10:00+00:00"
            write_json(os.path.join(d, "agents.json"), dict(reviews={"us-2026-12-14-X-radar_b": dict(
                market="us", symbol="X", grade="B", side="long", signal_time=st, reviewed_at="2026-12-14T15:12:00+00:00",
                verdict="approve", reports={})}))
            self.radar(d, [dict(symbol="X", strategy="radar_b", signal_time=st, ref_price=10, stop=9.9, target=10.2, score=70,
                                status="closed", ret_final=1.0, exit_time="2026-12-14T15:40:00+00:00")])
            ingest.run(d, log=lambda *a: None)
            c = {c["key"]: c for c in memory.cases(d)}[ingest.radar_key("X", "radar_b", st)]
            self.assertEqual(sorted(c["kinds"]), ["outcome", "review", "signal"])
            self.assertEqual(c["agents"]["judge"]["stance"], "bull")


if __name__ == "__main__":
    unittest.main()
