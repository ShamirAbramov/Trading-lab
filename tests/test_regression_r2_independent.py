"""Independent pre-merge check R2 / item 11 (Trading-lab-collab#1): the paired weekly AI-vs-rules comparison.

Written apart from the owner's tests in tests/test_regression_r1_r2_r4.py, with different fixtures. A test marked
expectedFailure DEMONSTRATES an open gap; remove the marker once it is fixed. Record-only code; nothing here
touches live trading.
"""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.brain import evaluate, memory

T0 = datetime(2026, 1, 5, 15, tzinfo=timezone.utc)   # a Monday


def case(key, t, ret, judge=None, action=None, lag=None, from_review=None):
    c = dict(key=key, t_event=t.isoformat(), agents={}, context={}, result=dict(ret_pct=ret))
    if judge:
        c["agents"]["judge"] = dict(stance=judge)
    if action:
        c["decision"] = dict(action=action)
    if lag is not None:
        c["context"]["review_lag_min"] = lag
        c["result"]["ret_from_review"] = from_review
    return c


def by_hand(cs):
    """The comparison done the slow way: per ISO week, rules = sum of every result, AI = sum of approved ones."""
    weeks = {}
    for c in cs:
        r = evaluate.judged_return(c)
        if r is None or "judge" not in c["agents"]:
            continue
        w = weeks.setdefault(evaluate._week(c["t_event"]), [0.0, 0.0])
        w[0] += r
        w[1] += r if c["agents"]["judge"]["stance"] == "bull" else 0.0
    return weeks


class R2Independent(unittest.TestCase):
    def test_totals_match_a_slow_recount(self):
        cs = []
        for w in range(26):
            for k in range(1 + w % 4):
                r = [1.2, -0.8, 0.3, -1.5][(w + k) % 4]
                cs.append(case(f"{w}-{k}", T0 + timedelta(weeks=w, days=k % 5, hours=k), r, "bull" if (w * k) % 3 else "bear"))
        cs.append(case("no-judge", T0, 9.0))                                  # no AI review: out of both arms
        p, hand = evaluate.paired_policy(cs), by_hand(cs)
        self.assertEqual(p["weeks"], len(hand))
        self.assertAlmostEqual(p["rules_total_pct"], round(sum(v[0] for v in hand.values()), 3))
        self.assertAlmostEqual(p["ai_total_pct"], round(sum(v[1] for v in hand.values()), 3))
        self.assertEqual(p["signals"], len(cs) - 1)

    def test_a_skip_earns_zero_not_the_missed_result(self):
        cs = [case(f"w{w}", T0 + timedelta(weeks=w), -2.0, "bear") for w in range(25)]
        p = evaluate.paired_policy(cs)
        self.assertEqual(p["ai_total_pct"], 0.0)
        self.assertEqual(p["rules_total_pct"], -50.0)
        self.assertEqual(p["verdict"], "ai_better")         # avoiding 25 losing weeks is a real edge

    def test_one_lucky_week_is_not_an_edge(self):
        cs = [case(f"w{w}", T0 + timedelta(weeks=w), 0.5, "bull") for w in range(24)]
        cs += [case(f"big{i}", T0 + timedelta(weeks=24, hours=i), -3.0, "bear") for i in range(10)]
        p = evaluate.paired_policy(cs)
        self.assertEqual(p["weeks"], 25)
        self.assertEqual(p["weeks_ai_better"], 1)
        self.assertEqual(p["verdict"], "not_proven")

    def test_many_trades_in_two_weeks_count_as_two_weeks(self):
        cs = [case(f"q{w}", T0 + timedelta(weeks=w), 0.4, "bull") for w in range(19)]
        for w in (19, 20):
            cs += [case(f"c{w}-{i}", T0 + timedelta(weeks=w, minutes=i), -1.0, "bear") for i in range(50)]
        p = evaluate.paired_policy(cs)
        self.assertEqual(p["weeks"], 21)
        self.assertEqual(p["verdict"], "not_proven")

    def test_late_review_is_judged_from_the_review_on_in_both_arms(self):
        cs = [case(f"w{w}", T0 + timedelta(weeks=w), -5.0, "bear", lag=30, from_review=-1.0) for w in range(25)]
        p = evaluate.paired_policy(cs)
        self.assertEqual(p["rules_total_pct"], -25.0)        # the loss before the review is nobody's call
        cs.append(case("late-unknown", T0, -5.0, "bear", lag=30, from_review=None))
        self.assertEqual(evaluate.paired_policy(cs)["signals"], 25)

    def test_results_known_after_as_of_are_left_out(self):
        with tempfile.TemporaryDirectory() as h:
            recs = []
            for w in range(25):
                t = (T0 + timedelta(weeks=w)).isoformat()
                known = "2026-12-01T00:00:00+00:00" if w < 10 else "2026-12-20T00:00:00+00:00"
                recs.append(dict(kind="review", key=f"k{w}", t_event=t, market="us", symbol=f"S{w}",
                                 agents=dict(judge=dict(stance="bear"))))
                recs.append(dict(kind="outcome", key=f"k{w}", t_event=t, t_known=known, market="us",
                                 result=dict(ret_pct=-1.0)))
            memory.append(h, recs)
            p = evaluate.run(h, as_of="2026-12-10T00:00:00+00:00", save=False)["paired_policy"]
        self.assertEqual(p["signals"], 10)
        self.assertEqual(p["verdict"], "not_proven")

    @unittest.expectedFailure
    def test_ai_arm_follows_the_real_decision_not_the_judge_alone(self):
        """OPEN QUESTION, shown as a gap: paired_policy measures the desk judge's approve/reject (the AI book that
        trades today). decision.py says the decision manager REPLACES approve/reject, and with no proven agent it
        follows the strategy's rule and enters even when the judge said bear. If the manager becomes the AI policy,
        R2 must read decision.action, or it books skips the AI never made. Remove the marker when R2 says which
        policy it measures and reads that policy's action."""
        cs = [case(f"w{w}", T0 + timedelta(weeks=w), -1.0, "bear", action="enter") for w in range(25)]
        p = evaluate.paired_policy(cs)
        self.assertEqual(p["ai_total_pct"], p["rules_total_pct"])
        self.assertEqual(p["verdict"], "not_proven")

    @unittest.expectedFailure
    def test_two_full_capital_signals_at_once_cannot_both_be_booked(self):
        """GAP (ChatGPT 07:11): each signal is one unit of capital, so two signals open at the same time sum two full
        returns. With one account and 100% per trade, the second cannot be taken. Rules book: +2 per week at most +1."""
        cs = []
        for w in range(25):
            t = T0 + timedelta(weeks=w)
            cs += [case(f"a{w}", t, 1.0, "bull"), case(f"b{w}", t + timedelta(minutes=1), 1.0, "bull")]
        self.assertLessEqual(evaluate.paired_policy(cs)["rules_total_pct"], 25.0)

    @unittest.expectedFailure
    def test_late_case_without_price_stays_in_the_denominator(self):
        """GAP (ChatGPT 07:11): a late review with no price from the review on is dropped from BOTH books, so a policy
        is never charged for the trade it took. The primary gate should keep it with each policy's real fallback."""
        cs = [case(f"w{w}", T0 + timedelta(weeks=w), 1.0, "bull") for w in range(25)]
        cs.append(case("late", T0 + timedelta(weeks=3, hours=1), -10.0, "bull", lag=30, from_review=None))
        self.assertEqual(evaluate.paired_policy(cs)["signals"], 26)


if __name__ == "__main__":
    unittest.main()
