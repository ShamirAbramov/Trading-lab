import unittest
from replay import replay


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.s = dict(symbol='AAA', strategy='a', stop=98, target=104,
                      signal_time='2026-12-15T20:49:59.999999+00:00',
                      seen='2026-12-15T20:49:59.999999+00:00')
        self.bars = [['15:50', 100, 101, 99, 100, 10], ['15:55', 100, 102, 99, 101, 10]]
        self.c = dict(day='2026-12-15', updated='2026-12-15T21:01:00Z', bars={'AAA': self.bars})

    def result(self):
        return replay([self.s], self.c)[0]

    def test_cost(self):
        self.assertEqual(self.result()['net_pct'], .75)

    def test_delay(self):
        self.s['seen'] = '2026-12-15T20:50:00Z'
        self.assertIn('15:55', self.result()['entry_time'])

    def test_missing_entry(self):
        self.bars.pop(0)
        self.assertEqual(self.result()['status'], 'no_fill')

    def test_missing_exit(self):
        self.bars.pop()
        self.assertEqual(self.result()['status'], 'pending')

    def test_tie(self):
        self.bars[0][2:4] = [105, 97]
        self.assertEqual(self.result()['net_pct'], -2.25)

    def test_gap(self):
        self.bars[1][1:5] = [95, 96, 94, 95]
        self.assertEqual(self.result()['exit_price'], 95)

    def test_id(self):
        self.assertEqual(len(replay([self.s, self.s, dict(self.s, strategy='b')], self.c)), 2)
        with self.assertRaises(ValueError):
            replay([self.s, dict(self.s, target=105)], self.c)

    def test_duplicate(self):
        self.bars.append(self.bars[0])
        self.assertEqual(self.result()['status'], 'duplicate_bar')

    def test_outcome_independence(self):
        self.assertEqual(self.result(), replay([dict(self.s, ret_final=100, entry=1)], self.c)[0])

    def test_empty_volume(self):
        self.bars[0][-1] = 0
        self.assertEqual(self.result()['status'], 'no_fill')
