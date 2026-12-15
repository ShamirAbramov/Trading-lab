import unittest
import pandas as pd
if __package__:
    from .weekly import weekly
else:
    from weekly import weekly


class Cadence(unittest.TestCase):
    def history(self):
        dates = pd.bdate_range(end='2020-12-23',periods=50).append(
            pd.to_datetime(['2020-12-31','2021-01-04','2021-01-06','2021-01-11']))
        df = pd.DataFrame(dict(regime='up',distance=.2,full=.1,
                               mature=dates+pd.offsets.BDay(5)),index=dates)
        df.loc['2020-12-23','mature'] = pd.Timestamp('2021-01-04')
        return df

    def test_monday_and_year_boundary(self):
        f = weekly(self.history())
        self.assertEqual(f.weekly_pick.tail(4).tolist(),
                         ['distance','distance','distance','full'])

    def test_future_loss_is_not_available(self):
        history = self.history()
        before = weekly(history)
        history.loc[history.mature >= '2021-01-04','full'] = 1.
        after = weekly(history)
        pd.testing.assert_series_equal(before.weekly_pick.loc[:'2021-01-06'],
                                       after.weekly_pick.loc[:'2021-01-06'])

    def test_regime_isolation(self):
        f = self.history()
        f.loc['2021-01-11','regime'] = 'volatile'
        self.assertEqual(weekly(f).weekly_pick.iloc[-1],'distance')

    def test_reject_bad_maturity(self):
        f = self.history()
        f.loc[f.index[0],'mature'] = f.index[0]
        with self.assertRaises(ValueError):
            weekly(f)
