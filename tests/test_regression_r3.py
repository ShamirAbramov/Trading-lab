"""Pre-merge check R3 (and the two findings next to it), journal-based.

R3: the decision manager must weigh the agents by what was known AT THE SIGNAL TIME. An evaluation saved later
(brain.json at 17:00) or results that became known after the signal must not change a 15:00 decision.
Also: the desk's own scoreboard / memory join by the time a result became known, not by calendar day,
and AI vs rules is measured like for like (same return for both arms, from the AI's decision on).
"""
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import agents
from tradinglab.brain import evaluate, live, memory
from tradinglab.core.io import write_json

SIG = "2026-12-14T15:00:00+00:00"
LATER = "2026-12-14T17:00:00+00:00"


def candidate(t=SIG):
    return dict(market="us", symbol="TEST", grade="A", side="long", signal_time=t, key=f"us-x-{t}",
                setup=dict(price=100.0, stop=98.0, target=104.0, score=70))


def review(t=SIG):
    reps = dict(technical=dict(stance="bear", confidence=90, role_he="t", reason_he="x"))
    return dict(market="us", side="long", signal_time=t, reviewed_at=t, reports=reps, data_quality=dict(verdict="ok"))


def journal(home, known_at):
    """45 past cases where 'technical' was always right; every result becomes known at `known_at`."""
    recs = []
    t0 = datetime(2026, 11, 1, 15, 0, tzinfo=timezone.utc)
    for i in range(45):
        t = t0 + timedelta(hours=12 * i)
        ret = 1.5 if i % 2 else -1.0
        k = f"P{i}"
        recs.append(dict(kind="review", key=k, t_event=t.isoformat(), market="us", symbol=k,
                         agents=dict(technical=dict(stance="bull" if ret > 0 else "bear"))))
        recs.append(dict(kind="outcome", key=k, t_event=t.isoformat(), t_known=known_at, market="us",
                         result=dict(ret_pct=ret)))
    memory.append(home, recs)


class R3(unittest.TestCase):
    def test_results_known_after_the_signal_do_not_move_the_decision(self):
        with tempfile.TemporaryDirectory() as h:
            journal(h, LATER)                                            # all 45 results became known at 17:00
            write_json(os.path.join(h, "brain.json"), dict(evaluated_at=LATER, agents=dict(technical=dict(
                status="proven", contribution_ci=(0.3, 0.9), calls=45))))   # newest evaluation says "proven"
            at15 = live.decide_for(h, review(SIG), candidate(SIG))
            self.assertEqual(at15["evaluated_as_of"], SIG)
            self.assertEqual((at15["weights"].get("technical") or {}).get("weight", 0.0), 0.0)
            self.assertEqual(at15["action"], "enter")                    # rule fallback: nobody proven at 15:00
            at18 = live.decide_for(h, review("2026-12-14T18:00:00+00:00"), candidate("2026-12-14T18:00:00+00:00"))
            self.assertGreater(at18["weights"]["technical"]["weight"], 0)   # sensitivity: at 18:00 it is proven
            self.assertEqual(at18["action"], "reject")

    def test_desk_scoreboard_and_memory_use_the_time_a_result_became_known(self):
        rv = dict(a=dict(key="a", symbol="TEST", market="us", day="2026-12-14", verdict="approve", ret_pct=2.0,
                         ret_known_at=LATER, reports=dict(news=dict(stance="bull", role_he="n"))),
                  b=dict(key="b", symbol="TEST", market="us", day="2026-12-13", verdict="reject", ret_pct=-1.0,
                         ret_known_at="2026-12-13T20:00:00+00:00", reports=dict(news=dict(stance="bear", role_he="n"))))
        board = agents.scoreboard(rv, as_of=SIG)
        self.assertEqual(board["news"]["calls"], 1)                     # 'a' closed at 17:00: not known at 15:00
        with tempfile.TemporaryDirectory() as h:
            write_json(os.path.join(h, "agents.json"), dict(reviews=rv))
            mem = agents._desk_memory(h, dict(candidate(), day="2026-12-14"))
            self.assertEqual([m["day"] for m in mem], ["2026-12-13"])

    def test_ai_vs_rules_is_like_for_like(self):
        cs = []
        for i, (verdict, whole, after, lag) in enumerate([("bull", 3.0, 0.5, 17), ("bear", -2.0, -0.2, 17),
                                                         ("bull", 1.0, None, 20), ("bear", 1.0, 1.0, 2)]):
            res = dict(ret_pct=whole)
            if after is not None and lag > 5:
                res["ret_from_review"] = after
            cs.append(dict(key=str(i), t_event=SIG, agents=dict(judge=dict(stance=verdict)),
                           context=dict(review_lag_min=lag), result=res))
        v = evaluate.ai_vs_rules(cs)
        self.assertEqual(v["left_out_late_no_price"], 1)                 # late review, no price at the review: out
        self.assertEqual(v["rules"]["sum_pct"], round(0.5 - 0.2 + 1.0, 3))   # both arms on the same returns
        self.assertEqual(v["ai"]["sum_pct"], 0.5)
        self.assertEqual(v["rejected"]["sum_pct"], 0.8)


if __name__ == "__main__":
    unittest.main()
