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

    def test_limit_fill_needs_penetration(self):
        prev = bar(0, 100, 100, 100, 100, 1)
        self.assertIsNone(CP.limit_fill([prev, bar(1, 100, 100, 97, 99, 1)]))      # touches 97, not 0.3% through
        f = CP.limit_fill([prev, bar(1, 100, 100, 96.6, 99, 1)])
        self.assertAlmostEqual(f["price"], 97.0)
        f = CP.limit_fill([prev, bar(1, 95, 96, 94, 95, 1)])                      # opened under the limit
        self.assertAlmostEqual(f["price"], 95.0)

    def test_limit_same_bar_stop_and_caps(self):
        end = T0 + timedelta(minutes=10)
        book = CP.empty_book("crypto_limit")
        f = CP.limit_fill([bar(0, 100, 100, 100, 100, 1), bar(1, 100, 100, 88, 89, 1)])
        t = CP.open_limit(book, "AAA", f, end)
        self.assertEqual((t["exit_reason"], book["open"]), ("stop", []))
        self.assertLess(t["pnl_ils"], 0)
        f = CP.limit_fill([bar(0, 100, 100, 100, 100, 1), bar(1, 100, 100, 96, 99, 1)])
        self.assertIsNotNone(CP.open_limit(book, "BBB", f, end))
        self.assertIsNone(CP.open_limit(book, "BBB", dict(f, bar_time="y"), end))   # one per coin
        CP.open_limit(book, "CCC", f, end)
        CP.open_limit(book, "DDD", f, end)
        self.assertIsNone(CP.open_limit(book, "EEE", f, end))                      # max 3 open
        done = CP.manage(book, "BBB", [bar(2, 97, 101, 96.5, 100, 1)], end + timedelta(minutes=5))
        self.assertEqual(done[0]["exit_reason"], "target")
        done = CP.manage(book, "CCC", [bar(2, 97, 98, 96.5, 97, 1)], end + timedelta(minutes=40))
        self.assertEqual(done, [])                                                 # 6-hour hold, not 30 min

    def test_limit_three_a_utc_day(self):
        book = CP.empty_book("crypto_limit")
        d0 = datetime(2026, 12, 23, 1, 0, tzinfo=timezone.utc)

        def fill(i, day=d0):
            return dict(bar_time=(day + timedelta(minutes=5 * i)).isoformat(), limit=97.0, price=97.0, bar_low=96.0)
        for i, c in enumerate(("A", "B", "C")):
            t = CP.open_limit(book, c, fill(i), d0)
            book["open"].remove(t)                                          # closed at once, slots free again
            book["closed"].append(t)
        self.assertIsNone(CP.open_limit(book, "D", fill(10), d0))           # 4th fill of the UTC day: no
        nxt = d0 + timedelta(days=1)
        self.assertIsNotNone(CP.open_limit(book, "D", fill(0, nxt), nxt))   # next UTC day: yes
        old = CP.empty_book("crypto_limit")                                 # before the start day: no cap
        d1 = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
        for i, c in enumerate(("A", "B", "C", "D")):
            t = CP.open_limit(old, c, fill(i, d1), d1)
            self.assertIsNotNone(t)
            old["open"].remove(t)
            old["closed"].append(t)

    def test_paper_only(self):
        src = open(CP.__file__).read() + open(".github/scripts/crypto_paper_run.py").read()
        for word in ("api_key", "secret", "/orders", "ALPACA", "binance.com/api"):
            self.assertNotIn(word, src)


if __name__ == "__main__":
    unittest.main()


class BtcTrendFilter(unittest.TestCase):
    def test_trend_on_off_and_short_history(self):
        from tradinglab import crypto_paper as CP
        up = [100.0] * 49 + [120.0]
        self.assertTrue(CP.btc_trend_on(up))
        self.assertFalse(CP.btc_trend_on([100.0] * 49 + [90.0]))
        self.assertIsNone(CP.btc_trend_on([100.0] * 30))

    def test_open_limit_respects_trend_after_since(self):
        from tradinglab import crypto_paper as CP
        from datetime import datetime, timezone
        book = CP.empty_book("crypto_limit")
        fill = dict(bar_time="2026-12-24T10:00:00+00:00", limit=100.0, price=100.0, bar_low=99.5)
        now = datetime(2026, 12, 24, 10, 5, tzinfo=timezone.utc)
        self.assertIsNone(CP.open_limit(book, "SOL", fill, now, trend_on=False))
        self.assertEqual(book["seen"]["SOL@2026-12-24T10:00:00+00:00"], "skipped_btc_trend")
        self.assertIsNone(CP.open_limit(book, "ETH", dict(fill), now, trend_on=None))
        self.assertIsNotNone(CP.open_limit(book, "ADA", dict(fill), now, trend_on=True))


def _prod(base, quote="USD", **kw):
    return dict(dict(id=f"{base}-{quote}", base_currency=base, quote_currency=quote, status="online",
                     trading_disabled=False), **kw)


def test_pick_coins_ranks_by_30day_dollar_turnover_and_skips_stables():
    from tradinglab import crypto_paper as CP
    prods = [_prod("BTC"), _prod("ETH"), _prod("USDT"), _prod("DOGE"), _prod("ETH", "EUR"),
             _prod("OLD", status="delisted"), _prod("HALT", trading_disabled=True)]
    stats = {"BTC-USD": dict(volume_30day="10", last="50000"), "ETH-USD": dict(volume_30day="1000", last="3000"),
             "USDT-USD": dict(volume_30day="1e12", last="1"), "DOGE-USD": dict(volume_30day="1e6", last="0.2"),
             "OLD-USD": dict(volume_30day="1e9", last="1"), "HALT-USD": dict(volume_30day="1e9", last="1")}
    coins, ranked = CP.pick_coins(prods, stats, n=2)
    assert coins == ["ETH", "BTC"] and ranked[0] == ("ETH", 3000000)


def test_universe_for_day_repicks_daily_keeps_recent_on_failure_and_never_falls_back_to_a_fixed_list():
    from tradinglab import crypto_paper as CP
    good = lambda: ([f"C{i}" for i in range(12)], [])
    def bad():
        raise RuntimeError("down")
    u1 = CP.universe_for_day(None, "2026-12-23", good)
    assert u1["coins"][0] == "C0" and u1["picked_for"] == "2026-12-23"
    assert CP.universe_for_day(u1, "2026-12-23", bad) is u1                 # same day: no refetch
    u2 = CP.universe_for_day(u1, "2026-12-25", bad)
    assert u2["coins"] == u1["coins"] and u2["stale_days"] == 2
    u3 = CP.universe_for_day(u1, "2026-12-27", bad)
    assert u3["coins"] == []                                                 # too old: no new entries
    assert CP.universe_for_day(None, "2026-12-23", bad)["coins"] == []
