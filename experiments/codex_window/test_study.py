import unittest
import numpy as np
import pandas as pd
if __package__:
    from .study import examples, logistic, split
else:
    from study import examples, logistic, split


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.s = pd.Series(100., index=pd.bdate_range('2018-08-01', periods=200))

    def test_strict_breakout_and_fifth_day(self):
        self.s.iloc[55] = 101
        rows = examples(self.s)
        self.assertEqual(rows.loc[self.s.index[49],'y'],0)
        self.assertEqual(rows.loc[self.s.index[50],'y'],1)
        self.assertEqual(rows.loc[self.s.index[55],'y'],0)
        self.assertEqual(rows.index[-1],self.s.index[-6])

    def test_missing_close_invalidates_both_sides(self):
        self.s.iloc[50] = np.nan
        self.assertTrue(examples(self.s).index.intersection(self.s.index[45:71]).empty)

    def test_purge(self):
        train,test = split(examples(self.s),2019)
        self.assertLess(train.mature.max(),test.index.min())
        self.assertEqual(train.index[-1],self.s.loc['2018'].index[-6])

    def test_future_cannot_change_score(self):
        s = self.s + np.random.default_rng(7).normal(size=len(self.s))
        def score(series):
            train,test = split(examples(series),2019)
            return logistic(train,test,['distance','one','five','vol'])[0]
        before = score(s)
        s.loc['2019-01-02':] *= 1.5
        self.assertAlmostEqual(score(s),before)

    def test_holdout(self):
        self.s.loc[pd.Timestamp('2024-01-01')] = 200
        with self.assertRaises(ValueError):
            examples(self.s)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            examples(pd.concat([self.s,self.s.iloc[-1:]]))
