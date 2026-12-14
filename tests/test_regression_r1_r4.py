"""Independent pre-merge checks R1-R4 from docs/INTEGRATION_PLAN.md (ChatGPT static findings, Trading-lab-collab#1).

Written separately from the owner's tests (tests/test_regression_r3.py) on purpose: different fixtures, same
point-in-time property. A test marked expectedFailure DEMONSTRATES an open gap; remove the marker once fixed.
Record-only code; nothing here touches live trading.
"""
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.brain import live, memory
from tradinglab.core.io import write_json

SIG = "2026-12-14T15:00:00+00:00"


def candidate(t=SIG):
    return dict(market="us", symbol="TEST", grade="A", side="long", signal_time=t, key=f"us-t-{t}",
                setup=dict(price=100.0, stop=98.0, target=104.0, score=70))


def review(t=SIG):
    reps = dict(technical=dict(stance="bear", confidence=90, role_he="t", reason_he="x"))
    return dict(market="us", side="long", signal_time=t, reviewed_at=t, reports=reps, data_quality=dict(verdict="ok"))


def cases(prefix, n, start, known_at, technical_right):
    """n past reviews + outcomes. 'technical' is right on every case (or wrong on every case)."""
    recs = []
    for i in range(n):
        t = start + timedelta(hours=6 * i)
        ret = 1.5 if i % 2 else -1.0
        right = "bull" if ret > 0 else "bear"
        wrong = "bear" if ret > 0 else "bull"
        k = f"{prefix}{i}"
        recs.append(dict(kind="review", key=k, t_event=t.isoformat(), market="us", symbol=k,
                         agents=dict(technical=dict(stance=right if technical_right else wrong))))
        recs.append(dict(kind="outcome", key=k, t_event=t.isoformat(), t_known=known_at, market="us",
                         result=dict(ret_pct=ret)))
    return recs


EARLY = cases("E", 20, datetime(2026, 11, 20, 15, tzinfo=timezone.utc), "2026-12-14T10:00:00+00:00", False)
LATE = cases("L", 60, datetime(2026, 11, 1, 15, tzinfo=timezone.utc), "2026-12-14T16:00:00+00:00", True)


def decide(records, brain_doc=None, t=SIG):
    with tempfile.TemporaryDirectory() as h:
        memory.append(h, records)
        if brain_doc is not None:
            write_json(os.path.join(h, "brain.json"), brain_doc)
        return live.decide_for(h, review(t), candidate(t))


def view(d):
    return dict(action=d.get("action"), weights={k: v.get("weight") for k, v in (d.get("weights") or {}).items()})


class R3DecisionUsesOnlyWhatWasKnownAtTheSignal(unittest.TestCase):
    def test_adding_results_known_after_the_signal_changes_nothing(self):
        base = decide(EARLY)
        perturbed = decide(EARLY + LATE)                               # 60 more cases, all known at 16:00
        self.assertIsNone(base.get("error"), base)
        self.assertEqual(view(base), view(perturbed))

    def test_a_newer_saved_evaluation_is_ignored(self):
        lie = dict(evaluated_at="2026-12-14T17:00:00+00:00",
                   agents=dict(technical=dict(status="proven", contribution_ci=(0.5, 0.9), calls=80)))
        self.assertEqual(view(decide(EARLY)), view(decide(EARLY, lie)))

    def test_sensitivity_same_journal_after_16_does_move_the_weight(self):
        # without this, the two tests above could pass because nothing ever changes the decision
        at15 = decide(EARLY + LATE)
        at17 = decide(EARLY + LATE, t="2026-12-14T17:00:00+00:00")
        self.assertEqual(at15["evaluated_as_of"], SIG)
        self.assertNotEqual(view(at15)["weights"].get("technical", 0.0), view(at17)["weights"].get("technical", 0.0))


if __name__ == "__main__":
    unittest.main()
