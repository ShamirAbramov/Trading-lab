import unittest,sqlite3,tempfile
from experiments.codex_paper.paper import Ledger, calibrate, observe, model_digest, record_event
class Test(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.cfg=dict(path=d.name+'/paper.db',sha='a'*40,model_hash='b'*64,data_hash='c'*64,freeze=100,threshold=.7,cost_pct=.25)
        self.l=Ledger(**self.cfg)
        self.addCleanup(self.l.db.close)
        self.l.predict('A',101,102,.7,.5)
    def test_cutoff(self):
        rows=[('development',1,9,p) for p in (.2,.5,.7)]
        self.assertEqual(calibrate(rows,10),.7)
        for split,t in [('paper',9),('OOS',9),('development',10)]:
            with self.assertRaises(ValueError): calibrate(rows+[(split,1,t,.9)],10)
    def test_no_future(self):
        for i in range(8): self.l.predict(str(i),103,104,.99,1)
        self.assertEqual(self.l.report()['selected']['signals'],9)
    def test_costs(self):
        self.l.predict('B',101,102,.3,1)
        self.l.settle('A',103,1)
        self.l.settle('B',103,.1)
        r=self.l.report()
        self.assertEqual(r['selected']['mean_net_r'],.5)
        self.assertAlmostEqual(r['skipped']['mean_net_r'],-.15)
        self.assertAlmostEqual(r['all']['mean_net_r'],.175)
    def test_time(self):
        for a,b in [(101,100),(103,102)]:
            with self.assertRaises(ValueError): self.l.predict('B',a,b,.5,1)
        for k,t in [('A',102),('unknown',105)]:
            with self.assertRaises(ValueError): self.l.settle(k,t,1)
    def test_pending(self):
        r=self.l.report()['all']
        self.assertIsNone(r['mean_net_r'])
        self.assertEqual(r['pending'],1)
    def test_repeat(self):
        with self.assertRaises(sqlite3.IntegrityError): self.l.predict('A',101,102,.4,1)
        self.l.settle('A',104,.1)
        with self.assertRaises(sqlite3.IntegrityError): self.l.settle('A',105,2)
    def test_config(self):
        with self.assertRaises(ValueError): Ledger(**dict(self.cfg,threshold=.8))
    def test_invalid(self):
        for p,r in [(float('nan'),1),(.5,0),(.5,float('inf'))]:
            with self.assertRaises(ValueError): self.l.predict('X',101,102,p,r)
    def test_reopen(self):
        self.l.db.close()
        other=Ledger(**self.cfg)
        self.addCleanup(other.db.close)
        self.assertEqual(other.run,self.l.run)
        other.settle('A',110,1)
        self.assertEqual(other.report()['selected']['mean_net_r'],.5)
    def test_week_stream(self):
        decisions=[]
        for i,p in enumerate([.72,.49,.85,.96,.99]):
            t=1673274600+86400*i
            decisions.append(observe(self.l,key='event'+str(i),signal=t,features=t,decision=t+2,score=p,risk_pct=1,max_age=10))
        self.assertEqual(decisions,[True,False,True,True,True])
        self.assertEqual(self.l.db.execute("SELECT selected FROM prediction WHERE key='event0'").fetchone()[0],1)
    def test_late_early(self):
        for t in [199,211]:
            with self.assertRaises(ValueError):
                observe(self.l,key='late',signal=200,features=190,decision=t,score=.8,risk_pct=1,max_age=10)

class Adapter(unittest.TestCase):
    def setUp(self):
        self.doc={'model':{'coefficients':[1]},'kind':'logit','active':False}
        self.l=Ledger(':memory:',sha='a'*40,model_hash=model_digest(self.doc),
                      data_hash='c'*64,freeze=100,threshold=.7,cost_pct=.25)
        self.addCleanup(self.l.db.close)
    def call(self,score=.75,delay=2,available=110):
        ticks=iter([110,110+delay])
        return record_event(self.l,self.doc,None,'AAA',{'risk_pct':.5},
            '1970-01-01T00:01:50+00:00',available_at=available,max_age=5,
            scorer=lambda *a:dict(prob=score,kind='logit',active=False) if score else None,
            clock=lambda:next(ticks))
    def test_paper_only(self):
        result=self.call()
        self.assertTrue(result['selected'])
        self.assertFalse(self.doc['active'])
        self.assertEqual(self.l.db.execute('select signal,decision from prediction').fetchone(),(110,112))
        self.l.settle(result['key'],115,1)
        self.assertEqual(self.l.report()['selected']['mean_net_r'],.5)
    def test_no_score(self):
        with self.assertRaises(ValueError): self.call(None)
    def test_changed_model(self):
        self.doc['model']['coefficients']=[2]
        with self.assertRaises(ValueError): self.call()
    def test_timeout(self):
        with self.assertRaises(ValueError): self.call(delay=6)
    def test_future_input(self):
        with self.assertRaises(ValueError): self.call(available=111)
