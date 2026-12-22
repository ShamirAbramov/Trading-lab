import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from tradinglab.paper_audit import (proof_set, eligible, attribution, concentration,
                                    payoff, reconciled, tie_key, paired_ai)

T = datetime(2026, 1, 5, 15, tzinfo=timezone.utc)


class Audit(unittest.TestCase):
    def setUp(self):
        self.ev = dict(grade="positive", n=30, mean_r=.3, ci_low_adj=.01)
        self.db = dict(mode="day", synthetic=False, published_at=T.isoformat(),
                       period=[(T - timedelta(days=n)).isoformat() for n in (30, 1)],
                       strategies={"s": dict(evidence=self.ev)})

    def test_gate(self):
        e = NS(proof_rules=proof_set(self.db, "day", 30))
        self.assertTrue(eligible(e, "s", T + timedelta(seconds=1)))
        self.assertFalse(eligible(e, "s", T))
        self.assertFalse(eligible(e, "s", T - timedelta(days=1)))
        self.assertFalse(eligible(e, "unknown", T))
        self.assertTrue(eligible(NS(), "s", T))

    def test_bad_inputs(self):
        for invalid in [None, {}, dict(self.db, mode="swing"), dict(self.db, synthetic=True),
                        dict(self.db, published_at="2026-01-05"), dict(self.db, period=[T.isoformat()]*3),
                        dict(self.db, published_at=(T-timedelta(days=2)).isoformat())]:
            self.assertEqual(proof_set(invalid, "day", 30), {})
        for field, value in [('grade','negative'), ('n',29), ('mean_r',float('nan')),
                             ('ci_low_adj',0), ('ci_low_adj',float('inf'))]:
            old = self.ev[field]
            self.ev[field] = value
            self.assertFalse(proof_set(self.db, "day", 30))
            self.ev[field] = old

    def test_ties(self):
        def rank(seq, t):
            return sorted(seq, key=lambda sym: tie_key(t, sym, "s"))
        self.assertEqual(rank("ABCD", T), rank("DCBA", T))
        self.assertGreater(len({rank("ABCD", T+timedelta(days=i))[0] for i in range(20)}), 1)

    def test_fx(self):
        pf = NS(start_rate=4, fx=NS(rate=lambda d: 5), fees_usd=3, fx_costs_usd=1,
                equity_usd=lambda: 94)
        a = attribution(pf, 400, T.date())
        self.assertEqual(a["trading_net_usd"], -5)
        self.assertEqual(a["total_ils"], 70)
        self.assertEqual(sum(a[k] for k in ("before_fees_ils","fees_ils","conversion_ils","currency_ils")),70)

    def test_payoff(self):
        rows = [dict(strategy='x',entry_time=T.isoformat(),pnl_ils=x) for x in (1,1,-3)]
        self.assertEqual(payoff(rows)["breakeven_nonflat_pct"],75)
        self.assertEqual(concentration(rows, timezone(timedelta(hours=-5)))[0]["entry_et"],"10:00")
        self.assertIsNone(payoff([])["avg_loss_ils"])

    def test_ledger(self):
        row = dict(day="d",symbol="X",entry=10,size_ils=100,pnl_ils=-2,market="תל אביב",exit=11)
        src = dict(symbol="X",open=10,size_ils=100,pnl_ils=-2,side="קנייה",exit="day_stop",ret_pct=-2,close=11)
        def view(records):
            return reconciled([row], {"d":{"trades":records}},lambda r: ("day_stop",9.82),{"day_stop":"stop"})[0]
        self.assertEqual(view([src])["outcome"],"stop")
        self.assertEqual(view([src])["pnl_ils"],-2)
        self.assertEqual(row["exit"],11)
        for records in ([],[src,src],[dict(src,pnl_ils=-1)]):
            self.assertEqual(view(records)["audit"],"unmatched")

    def test_paired(self):
        s = dict(symbol="X",status="closed",signal_time=T.isoformat(),ret_final=-1,
                 entry_time=(T+timedelta(minutes=5)).isoformat(),exit_time=(T+timedelta(minutes=8)).isoformat())
        r = dict(symbol="X",signal_time=T.isoformat(),market="us",side="long",verdict="reject",
                 reviewed_at=(T+timedelta(minutes=1)).isoformat())
        self.assertEqual(paired_ai([s],{"a":r})["filtered_mean_pct"],0)
        self.assertEqual(paired_ai([s,s],{"a":r})["matched"],0)
        self.assertEqual(paired_ai([s],{"a":dict(r,reviewed_at=s["entry_time"])})["matched"],0)
        self.assertEqual(paired_ai([s],{"a":dict(r,verdict="approve")})["filtered_mean_pct"],-1)


class NormalBookKeepsNoCandidateLog(unittest.TestCase):
    def test_same_candidate_logged_only_in_a_proof_book(self):
        """Codex 22.12 on #1: a behavior check, not only a text check. The same scripted buy runs once with
        proof_rules None (a normal book) and once with a proof rule dated before it. The normal book keeps no
        candidate log; the proof book logs it as queued. Both books make the same trade."""
        from datetime import datetime as _dt, timezone as _tz
        import test_engine as TE
        from tradinglab.engine.engine import Engine
        from tradinglab.strategies import Buy
        series = [TE.daily("AAA", [(100, 101, 99, 100), (100, 101, 99, 100), (101, 112, 100, 111),
                                   (111, 112, 110, 111)])]
        out = {}
        for label, rules in (("normal", None), ("proof", {"script_swing": _dt(2000, 1, 1, tzinfo=_tz.utc)})):
            TE.SCRIPT.clear()
            TE.SCRIPT.update({("AAA", 0): Buy(stop_pct=0.05, target_r=2)})
            e = Engine(TE.swing_cfg(), ["script_swing"], ["AAA"])
            e.proof_rules = rules
            r = e.run(series)
            out[label] = ([t["entry_time"] for t in r["trades"]], getattr(e, "selection", None))
        self.assertEqual(out["normal"][0], out["proof"][0])
        self.assertEqual(len(out["normal"][0]), 1)
        self.assertIsNone(out["normal"][1])
        self.assertEqual([x["decision"] for x in out["proof"][1]], ["queued"])

    def test_proof_rules_none_logs_nothing(self):
        """Claude review 22.12: a normal paper book sets proof_rules to None. The candidate log is for proof books
        only, so None must not start it (the patch first checked hasattr, which is true for None too)."""
        import ast, os
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "tradinglab", "engine", "engine.py"), encoding="utf-8").read()
        self.assertNotIn('hasattr(self, "proof_rules")', src)
        self.assertGreaterEqual(src.count('getattr(self, "proof_rules", None) is not None'), 4)
