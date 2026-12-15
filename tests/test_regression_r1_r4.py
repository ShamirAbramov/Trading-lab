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


# ---------------------------------------------------------------- R1: what the desk sees at the signal time
# Fixture (ChatGPT's): signal 14:35 UTC, radar / breadth / forecast / filing updates at 14:45, review at 15:00.
from datetime import datetime as _dt  # noqa: E402

from tradinglab import agents  # noqa: E402

R1_SIG = "2026-12-14T14:35:00+00:00"
R1_LATER = "2026-12-14T14:45:00+00:00"
R1_REVIEW = _dt(2026, 12, 14, 15, 0, tzinfo=timezone.utc)


def r1_home(h, radar_time, breadth_time, filing_day):
    os.makedirs(os.path.join(h, "signals"), exist_ok=True)
    os.makedirs(os.path.join(h, "market"), exist_ok=True)
    os.makedirs(os.path.join(h, "news"), exist_ok=True)
    write_json(os.path.join(h, "signals", "track_radar.json"), dict(signals=[dict(
        symbol="TEST", strategy="radar_a", signal_time=R1_SIG, ref_price=100.0, stop=98.0, target=104.0, score=80)]))
    write_json(os.path.join(h, "market", "radar.json"), dict(events=[dict(
        symbol="TEST", time=radar_time, rvol=9.9, change_pct=12.3, minutes=75)]))
    write_json(os.path.join(h, "breadth.json"), dict(updated=breadth_time, above50_pct=11.0, advancers=100, decliners=900))
    write_json(os.path.join(h, "news", "TEST.json"), dict(symbol="TEST", as_of=R1_LATER, headlines=[],
                                                          filings=[dict(form="S-3", filed=filing_day)], flags=[]))


class R1DeskSeesOnlyWhatExistedAtTheSignal(unittest.TestCase):
    def setup_for(self, radar_time):
        with tempfile.TemporaryDirectory() as h:
            r1_home(h, radar_time, "2026-12-14T14:00:00+00:00", "2026-12-13")
            return agents.candidates(h, R1_REVIEW)[0]["setup"]

    def facts_for(self, breadth_time, filing_day):
        with tempfile.TemporaryDirectory() as h:
            r1_home(h, "2026-12-14T14:30:00+00:00", breadth_time, filing_day)
            c = agents.candidates(h, R1_REVIEW)[0]
            return agents.facts(h, c)

    def test_fixture_reads_radar_facts_that_existed_before_the_signal(self):
        self.assertEqual(self.setup_for("2026-12-14T14:30:00+00:00").get("rvol"), 9.9)   # sanity: the join works

    @unittest.expectedFailure
    def test_radar_update_after_the_signal_is_not_joined(self):
        self.assertNotIn("rvol", self.setup_for(R1_LATER))           # 14:45 radar must not describe a 14:35 signal

    def test_fixture_breadth_before_the_signal_is_shown(self):
        self.assertEqual(self.facts_for("2026-12-14T14:00:00+00:00", "2026-12-13")["market"]["above50_pct"], 11.0)

    @unittest.expectedFailure
    def test_breadth_updated_after_the_signal_is_not_shown(self):
        m = self.facts_for(R1_LATER, "2026-12-13")["market"]
        self.assertTrue(m.get("above50_pct") is None or (m.get("as_of") or "") <= R1_SIG, m)

    @unittest.expectedFailure
    def test_filing_dated_after_the_signal_day_is_not_shown(self):
        f = self.facts_for("2026-12-14T14:00:00+00:00", "2026-12-15")["news"]["sec_filings"]
        self.assertEqual(f, [])


# ---------------------------------------------------------------- R4: stable identity of a signal and its result
from tradinglab.brain import ingest  # noqa: E402

R4_A = dict(symbol="TEST", strategy="radar_a", signal_time="2026-12-14T14:40:00+00:00", ref_price=100.0, stop=98.0,
            target=104.0, score=70, status="open")
R4_B = dict(symbol="TEST", strategy="radar_a", signal_time="2026-12-14T14:35:00+00:00", ref_price=101.0, stop=99.0,
            target=105.0, score=60, status="closed", ret_final=-2.0, exit_time="2026-12-14T15:10:00+00:00")


def r4_ingest(h, signals):
    os.makedirs(os.path.join(h, "signals"), exist_ok=True)
    write_json(os.path.join(h, "signals", "track_radar.json"), dict(signals=signals))
    return ingest.run(h, log=lambda *a: None)


class R4SignalAndResultKeepTheirIdentity(unittest.TestCase):
    """ChatGPT's scenario: A (14:40, still open) is ingested first; a late backfill then adds an EARLIER signal B
    (14:35, closed at -2%). B's result must stay with B, never land on A."""

    def run_scenario(self, *rounds):
        with tempfile.TemporaryDirectory() as h:
            for sigs in rounds:
                r4_ingest(h, sigs)
            return memory.cases(h)

    def test_fixture_without_backfill_keeps_b_result_on_b(self):
        cs = self.run_scenario([R4_B, R4_A])                    # both present from the start: correct today
        with_result = [c for c in cs if c.get("result")]
        self.assertEqual([((c.get("features") or {}).get("score"), c["result"]["ret_pct"]) for c in with_result], [(60.0, -2.0)])

    @unittest.expectedFailure
    def test_backfilled_earlier_signal_does_not_hand_its_result_to_a(self):
        cs = self.run_scenario([R4_A], [R4_B, R4_A], [R4_A])
        # the -2% result must sit on a case carrying B's own features (score 60), not A's (score 70)
        with_result = [c for c in cs if c.get("result")]
        self.assertEqual([((c.get("features") or {}).get("score"), c["result"]["ret_pct"]) for c in with_result], [(60.0, -2.0)])

    @unittest.expectedFailure
    def test_every_ingested_signal_keeps_its_own_case(self):
        cs = self.run_scenario([R4_A], [R4_B, R4_A])
        # each signal's features appear on exactly one case (B's signal record must not be dropped as a duplicate id)
        self.assertEqual(sorted((c.get("features") or {}).get("score") for c in cs), [60.0, 70.0])


if __name__ == "__main__":
    unittest.main()
