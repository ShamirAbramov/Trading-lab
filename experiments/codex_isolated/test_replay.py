import unittest
from .replay import replay


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.s = dict(symbol='AAA', strategy='a', stop=98, target=104,
                      signal_time='2026-12-15T20:49:59.999999+00:00',
                      seen='2026-12-15T20:49:59.999999+00:00')
        self.bars = [['15:50', 100, 101, 99, 100, 10], ['15:55', 100, 102, 99, 101, 10]]
        self.c = dict(day='2026-12-15', updated='2026-12-15T21:01:00Z', session_by_symbol={'AAA': '2026-12-15'}, bars={'AAA': self.bars})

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

    def test_shared_date_alone(self):
        del self.c['session_by_symbol']
        self.assertEqual(self.result()['status'], 'unverified_session')
        self.assertNotIn('net_pct', self.result())

    def test_stale_symbol(self):
        self.c['session_by_symbol']['AAA'] = '2026-12-14'
        self.assertEqual(self.result()['status'], 'wrong_session')

    def test_dst_order(self):
        self.c = dict(day='2023-03-13', updated='2023-03-13T20:00:00Z', bars={
            'AAA': [['2023-03-10T20:55:00Z', 100, 101, 99, 100, 10]],
            'BBB': [['2023-03-13T19:55:00Z', 100, 101, 99, 100, 10]]})
        self.s.update(signal_time='2023-03-13T19:54:00Z', seen='2023-03-13T19:54:00Z')
        events = [self.s, dict(self.s, symbol='BBB')]
        first = replay(events, self.c)
        self.c['bars'] = dict(reversed(list(self.c['bars'].items())))
        self.assertEqual(first, replay(events[::-1], self.c))
        self.assertEqual([r['status'] for r in first], ['wrong_session', 'closed'])

    def test_mixed_day(self):
        self.bars[1][0] = '2026-12-14T20:55:00Z'
        self.assertEqual(self.result()['status'], 'wrong_session')

    def test_naive(self):
        self.bars[0][0] = '2026-12-15T15:50:00'
        self.assertEqual(self.result()['status'], 'invalid_time')

    def test_off_grid(self):
        self.bars[0][0] = '2026-12-15T20:50:00.000001Z'
        self.assertEqual(self.result()['status'], 'invalid_time')

    def test_fall_dst(self):
        self.c.update(day='2023-11-06', updated='2023-11-06T21:00:00Z')
        del self.c['session_by_symbol']
        self.s.update(signal_time='2023-11-06T20:49:00Z', seen='2023-11-06T20:49:00Z')
        self.bars[0][0] = '2023-11-06T20:50:00Z'
        self.bars[1][0] = '2023-11-06T20:55:00Z'
        self.assertEqual(self.result()['net_pct'], .75)

    def test_nanosecond_not_truncated(self):
        self.bars[0][0] = '2026-12-15T20:50:00.000000001Z'
        self.assertEqual(self.result()['status'], 'invalid_time')

    def test_exchange_calendar_rejects_market_closure(self):
        for day in ('2025-01-09', '2026-12-25', '2026-12-19'):
            with self.subTest(day=day), self.assertRaisesRegex(ValueError, 'not an NYSE'):
                replay([], dict(self.c, day=day))

    def test_exchange_calendar_rejects_shortened_session(self):
        with self.assertRaisesRegex(ValueError, 'requires a full NYSE'):
            replay([], dict(self.c, day='2026-11-27', updated='2026-11-27T21:01:00Z'))
