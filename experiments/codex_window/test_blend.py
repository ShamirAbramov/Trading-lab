import unittest
import pandas as pd
import numpy as np
if __package__:
    from .blend import weight, blend
else:
    from blend import weight, blend


class BlendTests(unittest.TestCase):
    def history(self):
        dates = pd.bdate_range('2018-08-01',periods=150)
        return pd.DataFrame(dict(regime='up',p_distance=.3,p_full=.7,event=1.,
                                 distance=.49,full=.09,mature=dates+pd.offsets.BDay(5)),index=dates)

    def test_warmup_and_limits(self):
        h = self.history()
        self.assertEqual(weight(h.iloc[:49]),.5)
        self.assertEqual(weight(h),1.)
        self.assertEqual(weight(h.assign(event=0.)),0.)

    def test_identical_predictions(self):
        self.assertEqual(weight(self.history().assign(p_full=.3)),.5)

    def test_availability(self):
        h = self.history()
        day = pd.Timestamp('2019-01-21')
        a = blend(h)
        h.loc[h.mature>=day,'event'] = 0.
        b = blend(h)
        pd.testing.assert_series_equal(a.p_blend.loc[:'2019-01-25'],b.p_blend.loc[:'2019-01-25'])

    def test_unseen_regime(self):
        h = self.history()
        h.loc[h.index[-1],'regime'] = 'down'
        self.assertAlmostEqual(blend(h).p_blend.iloc[-1],.5)
