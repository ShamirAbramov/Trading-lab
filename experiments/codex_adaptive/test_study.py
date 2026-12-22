import unittest
import numpy as np
import pandas as pd
from .study import net, simulate


class Checks(unittest.TestCase):
    def setUp(self):
        self.p = pd.Series(np.exp(np.random.default_rng(42).normal(
            .0005,.015,1450).cumsum()),index=pd.bdate_range('2010-01-01',periods=1450))

    def test_future_cannot_change_decisions(self):
        w,_,a=simulate(self.p,10)
        other=self.p.copy()
        pivot=w.index[175]
        other.loc[other.index>pivot] *= .5
        x,_,b=simulate(other,10)
        pd.testing.assert_frame_equal(a.loc[:pivot],b.loc[:pivot])
        pd.testing.assert_frame_equal(w.loc[:pivot].drop(columns='matched'),
                                      x.loc[:pivot].drop(columns='matched'))

    def test_delay_and_flat_exit(self):
        w,r,a=simulate(self.p,10)
        i=self.p.index.get_loc(w.index[0])
        self.assertEqual(a.fill.iloc[0],self.p.index[i+1])
        self.assertEqual(a.known.iloc[0],self.p.index[i+2])
        self.assertAlmostEqual(r.hold.iloc[0],self.p.iloc[i+2]/self.p.iloc[i+1]-1-.001)
        self.assertAlmostEqual(r.hold.iloc[-1],self.p.iloc[-1]/self.p.iloc[-2]-1-.001)

    def test_net_crossing(self):
        w=pd.Series([1.,1.,.5,0.])
        np.testing.assert_allclose(net(w,0.,.001),[-.001,0,-.0005,-.0005])

    def test_cash_in_decline(self):
        w,_,_=simulate(self.p*0+np.linspace(3,1,len(self.p)),10)
        self.assertFalse(w.adaptive.any())

    def test_eval_gap(self):
        self.p.attrs['gaps']=[self.p.index[-20]]
        with self.assertRaises(ValueError):
            simulate(self.p,10)

    def test_duplicate_dates(self):
        with self.assertRaises(ValueError):
            simulate(pd.concat([self.p,self.p]),10)
