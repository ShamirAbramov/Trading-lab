import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as Bar

from tradinglab import tracking
from tradinglab.tracking_causal import publication_audit

UTC=timezone.utc
def ts(h,m,s=0):
    return datetime(2026,12,29,h,m,s,tzinfo=UTC)
def b(h,m,o=100,hi=101,lo=99,c=100):
    return Bar(time=ts(h,m),open=o,high=hi,low=lo,close=c)
def r(**kw):
    return dict(symbol="S",strategy="ema_pullback",signal_time=ts(15,0).isoformat(),
                seen=ts(15,10,20).isoformat(),ref_price=98,stop=95,target=105,status="waiting",**kw)

class PublicationTests(unittest.TestCase):
    def test_late_signal_excludes_earlier_target(self):
        bars=[b(15,5,100,110,99),b(15,10,100,108,99),b(15,15,102,103,101,102)]
        s=tracking.follow(r(),bars,"day",now=ts(15,20))
        self.assertEqual(s["entry_time"],ts(15,15).isoformat())
        self.assertEqual(s["entry"],102)
        self.assertIsNone(s["outcome"])
    def test_radar_does_not_fill_alert_reference(self):
        s=tracking.follow(r(),[b(15,15,102,106,101,105)],"radar",now=ts(15,20))
        self.assertEqual(s["entry"],102)
        self.assertEqual(s["outcome"],"target")
        self.assertEqual(s["entry_basis"],"post_seen_5m_open_v2")
        self.assertEqual(publication_audit([s])["eligible_model_closed"],1)
    def test_missing_first_bar_not_replaced(self):
        s=tracking.follow(r(),[b(15,20)],"day",now=ts(15,25))
        self.assertEqual(s["publication_issue"],"missing_bar")
        self.assertEqual(s["entry_basis"],"unresolved")
    def test_gap_before_exit_not_resolved(self):
        s=tracking.follow(r(),[b(15,15),b(15,25,100,110,99)],"day",now=ts(15,30))
        self.assertEqual(s["status"],"open")
        self.assertEqual(s["publication_issue"],"missing_bar")
    def test_exit_before_later_gap_remains_resolved(self):
        s=tracking.follow(r(),[b(15,15,100,106,99,105),b(15,25)],"day",now=ts(15,30))
        self.assertEqual(s["outcome"],"target")
    def test_incomplete_bar(self):
        s=tracking.follow(r(),[b(15,15,100,106,99,105)],"day",now=ts(15,18))
        self.assertEqual(s["publication_issue"],"awaiting_completed_bar")
    def test_missing_seen(self):
        rec=r(); rec.pop("seen")
        s=tracking.follow(rec,[b(15,15)],"day")
        self.assertEqual(s["publication_issue"],"missing_observation_time")
    def test_crossed_levels_before_entry(self):
        s=tracking.follow(r(),[b(15,15,106,107,105,106)],"day",now=ts(15,20))
        self.assertEqual(s["outcome"],"levels_crossed_before_entry")
        self.assertEqual(s["status"],"expired")
    def test_legacy_not_evidence(self):
        old=dict(r(),status="closed",entry_time=ts(15,5).isoformat(),exit_time=ts(15,10).isoformat(),ret_final=2)
        a=publication_audit([old])
        self.assertEqual(a["entry_before_seen"],1)
        self.assertEqual(a["exit_before_seen"],1)
        self.assertEqual(a["eligible_model_closed"],0)
        self.assertEqual(a["legacy_or_unverified"],1)
    def test_stop_wins_same_bar(self):
        s=tracking.follow(r(),[b(15,15,100,106,94,100)],"day",now=ts(15,20))
        self.assertEqual(s["outcome"],"stop")
    def test_old_unfinished_ghost_entry_removed(self):
        rec=dict(r(),entry=100,entry_time=ts(15,5).isoformat(),ret_final=2)
        s=tracking.follow(rec,[b(15,20)],"day",now=ts(15,25))
        self.assertNotIn("entry",s)
        self.assertNotIn("ret_final",s)
    def test_seen_after_close(self):
        rec=r(); rec["seen"]=ts(21,0).isoformat()
        s=tracking.follow(rec,[b(15,15)],"day",now=ts(21,5))
        self.assertEqual(s["publication_issue"],"observation_after_last_entry")

if __name__=="__main__":
    unittest.main()
