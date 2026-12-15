import unittest
import numpy as np
import pandas as pd
if __package__:
    from .regimes import classify, choose, evaluate
else:
    from regimes import classify, choose, evaluate


class RegimeTests(unittest.TestCase):
    def test_volatility_priority_and_boundaries(self):
        actual = classify(np.array([.03,.02,-.02,-.03,.1]),np.array([1,1,1,1,2]),1)
        self.assertEqual(actual.tolist(),['up','range','range','down','volatile'])

    def test_small_sample_and_ties(self):
        past = pd.DataFrame({'full':[.1]*50,'distance':[.2]*50})
        self.assertEqual(choose(past.iloc[:-1]),'distance')
        self.assertEqual(choose(past),'full')
        self.assertEqual(choose(past.assign(distance=.1)),'distance')

    def test_future_invariance(self):
        days = pd.bdate_range('2016-01-01','2023-12-29')
        s = pd.Series(np.exp(np.random.default_rng(9).normal(0,.01,len(days)).cumsum()),index=days)
        a = evaluate(s)
        s.loc['2021-01-04':] *= 1.5
        b = evaluate(s)
        pd.testing.assert_frame_equal(a.loc[:'2020',['regime','pick']], b.loc[:'2020',['regime','pick']])
        # First decisions of 2021 must exclude late December's unripe labels.
        self.assertEqual(a.loc['2021'].iloc[0].pick,b.loc['2021'].iloc[0].pick)
