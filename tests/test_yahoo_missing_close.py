import unittest
from datetime import datetime, timezone

from tradinglab.data.providers import YahooProvider


def js(close_last, rmt_utc, price=725.0):
    ts = [int(datetime(2026, 12, d, 14, 30, tzinfo=timezone.utc).timestamp()) for d in (18, 21, 22)]
    return {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "America/New_York", "regularMarketPrice": price,
                 "regularMarketTime": int(rmt_utc.timestamp()), "regularMarketDayHigh": 729.05,
                 "regularMarketDayLow": 724.55, "regularMarketVolume": 70000000},
        "timestamp": ts,
        "indicators": {"quote": [{"open": [717.0, 731.3, 728.9], "high": [728.4, 733.4, 729.05],
                                  "low": [714.7, 728.3, 724.55], "close": [727.4, 731.5, close_last],
                                  "volume": [101e6, 50e6, 41e6]}],
                       "adjclose": [{"adjclose": [727.4, 731.5, close_last]}]}}]}}


class YahooMissingClose(unittest.TestCase):
    def test_finished_session_close_taken_from_meta(self):
        s = YahooProvider.parse("SPY", js(None, datetime(2026, 12, 22, 21, 0, tzinfo=timezone.utc)), "1d")
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-22")
        self.assertEqual(s.bars[-1].close, 725.0)
        self.assertEqual(s.bars[-1].volume, 70000000)

    def test_unfinished_session_still_dropped(self):
        s = YahooProvider.parse("SPY", js(None, datetime(2026, 12, 22, 18, 0, tzinfo=timezone.utc)), "1d")
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-21")

    def test_meta_from_another_day_not_used(self):
        s = YahooProvider.parse("SPY", js(None, datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)), "1d")
        self.assertEqual(s.bars[-1].time.date().isoformat(), "2026-12-21")

    def test_normal_close_untouched(self):
        s = YahooProvider.parse("SPY", js(726.0, datetime(2026, 12, 22, 21, 0, tzinfo=timezone.utc)), "1d")
        self.assertEqual(s.bars[-1].close, 726.0)


class _Alp:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def bars(self, symbols, tf, start, end):
        self.calls.append(list(symbols))
        return {x: self.rows.get(x, []) for x in symbols}


class _AlpProv:
    name = "alpaca"
    def __init__(self, rows):
        self.data = _Alp(rows)


class _Yahoo:
    name, synthetic, supports_intraday = "yahoo", False, True
    def available(self):
        return True
    def daily(self, symbol, start, end):
        rmt = datetime(2026, 12, 23, 18, 0, tzinfo=timezone.utc)          # today's session running
        j = js(None, rmt)
        r = j["chart"]["result"][0]
        r["timestamp"].append(int(datetime(2026, 12, 23, 14, 30, tzinfo=timezone.utc).timestamp()))
        q = r["indicators"]["quote"][0]
        for k, v in (("open", 725.0), ("high", 727.0), ("low", 722.0), ("close", 724.0), ("volume", 3e7)):
            q[k].append(v)
        r["indicators"]["adjclose"][0]["adjclose"].append(724.0)
        return YahooProvider.parse(symbol, j, "1d")


def _bar(d, c):
    from tradinglab.core.bars import Bar
    return Bar(datetime(2026, 12, d, 5, 0, tzinfo=timezone.utc), c - 1, c + 1, c - 2, c, 1e6)


class GapRepair(unittest.TestCase):
    def chain(self, rows):
        from tradinglab.data.providers import FallbackProvider
        fp = FallbackProvider([_Yahoo()])
        fp._repair_src = _AlpProv(rows)
        return fp

    def test_mid_series_gap_filled_from_alpaca_in_one_batch(self):
        from datetime import date
        fp = self.chain({"SPY": [_bar(21, 731.6), _bar(22, 725.1)], "QQQ": [_bar(21, 600.0), _bar(22, 601.0)]})
        fp.hint(["SPY", "QQQ"])
        s = fp.daily("SPY", date(2026, 11, 1), date(2026, 12, 23))
        self.assertEqual([b.time.date().day for b in s.bars[-3:]], [21, 22, 23])
        self.assertEqual(s.bars[-2].close, 725.1)
        self.assertEqual(s.source, "yahoo+alpaca")
        fp.daily("QQQ", date(2026, 11, 1), date(2026, 12, 23))
        self.assertEqual(len(fp._repair_src.data.calls), 1)          # both symbols in one request

    def test_no_fill_when_reference_close_disagrees(self):
        from datetime import date
        fp = self.chain({"SPY": [_bar(21, 365.0), _bar(22, 362.0)]})           # other price basis (e.g. split)
        s = fp.daily("SPY", date(2026, 11, 1), date(2026, 12, 23))
        self.assertNotIn(22, [b.time.date().day for b in s.bars])

    def test_no_repair_source_keeps_series(self):
        from datetime import date
        fp = self.chain({})
        fp._repair_src = False
        s = fp.daily("SPY", date(2026, 11, 1), date(2026, 12, 23))
        self.assertNotIn(22, [b.time.date().day for b in s.bars])


if __name__ == "__main__":
    unittest.main()
