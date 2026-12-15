import unittest
import numpy as np
import pandas as pd
if __package__:
    from .panel import intervals,daily,MODELS,SECTORS,STOCKS,evaluate
else:
    from panel import intervals,daily,MODELS,SECTORS,STOCKS,evaluate


class PanelTests(unittest.TestCase):
    def test_universe(self):
        self.assertEqual(len(set(SECTORS+STOCKS)),31)
        self.assertNotIn('SPY',SECTORS+STOCKS)

    def test_equal_days(self):
        idx = pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02'])
        f = pd.DataFrame({k:[1.,0.,0.] for k in MODELS+['event','p_blend','p_full']},index=idx)
        self.assertEqual(daily(f).blend.mean(),.5)

    def test_blocks_keep_dates_together(self):
        x = np.arange(103)/103
        f = intervals(pd.DataFrame({'a':x,'b':2*x,'c':np.ones(103)}),20,500)
        np.testing.assert_allclose(f.loc['a']*2,f.loc['b'])
        np.testing.assert_allclose(f.loc['c'],1.)

    def test_missing_group(self):
        with self.assertRaises(ValueError):
            intervals(pd.DataFrame({'a':[np.nan,np.nan,np.nan]}),2,10)

    def test_short_training_history(self):
        s = pd.Series(np.arange(280)+10.,index=pd.bdate_range('2018-11-01',periods=280))
        self.assertTrue(evaluate(s,min_train=200).empty)

    def test_partial_group_uses_observed_count(self):
        f = pd.DataFrame({'a':[.5]*100,'b':[1.]*100})
        f.loc[42:46,'b'] = np.nan
        result = intervals(f,20,100)
        np.testing.assert_allclose(result.loc['b'],1.)
