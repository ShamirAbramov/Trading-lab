import unittest
from datetime import datetime, timedelta, timezone

from tradinglab import crypto_paper as CP

T0 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)


def bar(i, o, h, l, c, v):
    return dict(time=(T0 + timedelta(minutes=5 * i)).isoformat(), open=o, high=h, low=l, close=c, volume=v)


PREV = [bar(-300 + i, 100, 100, 100, 100, 10.0) for i in range(288)]


class CryptoPaperTest(unittest.TestCase):
    def test_signal_needs_drop_and_volume(self):
        self.assertIsNotNone(CP.signal([bar(0, 100, 100, 94, 94.9, 150)], PREV))
        self.assertIsNone(CP.signal([bar(0, 100, 100, 94, 96, 150)], PREV))        # only -4%
        self.assertIsNone(CP.signal([bar(0, 100, 100, 94, 94.9, 50)], PREV))       # volume 5x
        self.assertIsNone(CP.signal([bar(0, 100, 100, 94, 94.9, 150)], PREV[:50]))  # no normal volume yet

    def test_entry_once_and_cap(self):
        book = CP.empty_book()
        sig = CP.signal([bar(0, 100, 100, 94, 94.9, 150)], PREV)
        now = T0 + timedelta(minutes=5, seconds=20)
        self.assertIsNotNone(CP.open_trade(book, "AAA", sig, 95.0, now))
        self.assertIsNone(CP.open_trade(book, "AAA", sig, 95.0, now))            # same signal twice
        for c in ("B", "C"):
            CP.open_trade(book, c, dict(sig, bar_time=sig["bar_time"]), 10.0, now)
        self.assertIsNone(CP.open_trade(book, "D", sig, 10.0, now))              # max 3 open
        self.assertEqual(len(book["open"]), 3)

    def test_exits(self):
        now = T0 + timedelta(minutes=5, seconds=20)
        for bars, why in (([bar(2, 95, 96, 90, 91, 1)], "stop"), ([bar(2, 95, 100, 95, 99, 1)], "target"),
                          ([bar(2, 95, 101, 90, 99, 1)], "stop")):                 # both hit: the stop counts
            book = CP.empty_book()
            CP.open_trade(book, "AAA", dict(bar_time="x", drop=-0.05, vol_x=12), 95.0, now)
            done = CP.manage(book, "AAA", bars, now + timedelta(minutes=10))
            self.assertEqual(done[0]["exit_reason"], why)
        book = CP.empty_book()
        CP.open_trade(book, "AAA", dict(bar_time="x", drop=-0.05, vol_x=12), 95.0, now)
        self.assertEqual(CP.manage(book, "AAA", [bar(2, 95, 96, 94, 95.5, 1)], now + timedelta(minutes=10)), [])
        self.assertEqual(CP.manage(book, "AAA", [bar(2, 95, 96, 94, 95.5, 1)], now + timedelta(minutes=31)), [])
        done = CP.manage(book, "AAA", [bar(2, 95, 96, 94, 95.5, 1)], now + timedelta(minutes=36))
        self.assertEqual(done[0]["exit_reason"], "time")
        self.assertAlmostEqual(done[0]["ret_pct"], 100 * (95.5 / 95 - 1 - 0.002), places=2)

    def test_bars_before_entry_ignored(self):
        now = T0 + timedelta(minutes=5, seconds=20)
        book = CP.empty_book()
        CP.open_trade(book, "AAA", dict(bar_time="x", drop=-0.05, vol_x=12), 95.0, now)
        self.assertEqual(CP.manage(book, "AAA", [bar(0, 100, 100, 50, 94.9, 1)], now + timedelta(minutes=2)), [])

    def test_bar_after_window_ignored(self):
        # Codex 21.12 01:51Z: a bar that starts after entry + 30 min must not stop the trade
        now = datetime(2026, 12, 21, 10, 0, 15, tzinfo=timezone.utc)
        book = CP.empty_book()
        CP.open_trade(book, "AAA", dict(bar_time="x", drop=-0.05, vol_x=12), 100.0, now)
        bars = [dict(time=(datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc) + timedelta(minutes=5 * i)).isoformat(),
                     open=100, high=101, low=99, close=100, volume=1) for i in range(1, 7)]
        bars.append(dict(time=datetime(2026, 12, 21, 10, 35, tzinfo=timezone.utc).isoformat(), open=100, high=106,
                         low=95, close=100, volume=1))
        done = CP.manage(book, "AAA", bars, datetime(2026, 12, 21, 10, 40, 15, tzinfo=timezone.utc))
        self.assertEqual((done[0]["exit_reason"], done[0]["exit"]), ("time", 100))

    def test_paper_only(self):
        src = open(CP.__file__).read() + open(".github/scripts/crypto_paper_run.py").read()
        for word in ("api_key", "secret", "/orders", "ALPACA", "binance.com/api"):
            self.assertNotIn(word, src)


if __name__ == "__main__":
    unittest.main()
