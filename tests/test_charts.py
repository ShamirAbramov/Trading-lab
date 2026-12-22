import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from tradinglab import charts
from tradinglab.core.bars import Bar
from tradinglab.data.providers import YahooProvider

NOW = datetime(2026, 12, 22, 13, 0, tzinfo=timezone.utc)


def yahoo_js(times, base=100.0):
    return {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Jerusalem"}, "timestamp": [int(t.timestamp()) for t in times],
                                  "indicators": {"quote": [{"open": [base] * len(times), "high": [base + 1] * len(times),
                                                            "low": [base - 1] * len(times), "close": [base + .5] * len(times),
                                                            "volume": [0] + [10] * (len(times) - 1)}]}}]}}


class FakeYahoo(YahooProvider):
    def __init__(self):
        self.urls = []

    def _get(self, url, ttl=300):
        self.urls.append(url)
        t0 = datetime(2026, 12, 22, 7, 55, tzinfo=timezone.utc)            # 09:55 Israel: the pre-open quote
        return yahoo_js([t0 + timedelta(minutes=5 * i) for i in range(6)])


class ChartsTest(unittest.TestCase):
    def test_tel_aviv_pre_open_bar_dropped_and_parts_kept(self):
        yp = FakeYahoo()
        doc = charts.build("ESLT.TA", "ta", None, NOW, yp=yp)
        self.assertEqual(doc["m5"][0][0], int(datetime(2026, 12, 22, 8, 0, tzinfo=timezone.utc).timestamp()))
        self.assertEqual(len(doc["m5"]), 5)
        self.assertEqual(len(yp.urls), 4)                                   # m1, m5, h1, d1
        again = charts.build("ESLT.TA", "ta", doc, NOW + timedelta(minutes=5), yp=yp)
        self.assertEqual(len(yp.urls), 5)                                   # only m1 is due after 5 minutes
        self.assertEqual(again["h1"], doc["h1"])

    def test_failed_read_keeps_old_candles(self):
        class Bad(FakeYahoo):
            def _get(self, url, ttl=300):
                raise RuntimeError("down")
        doc = charts.build("ESLT.TA", "ta", dict(m1=[[1, 1, 1, 1, 1, 1]], got=dict(m1=0)), NOW, yp=Bad())
        self.assertEqual(doc["m1"], [[1, 1, 1, 1, 1, 1]])
        self.assertIn("m1", doc["errors"])

    def test_coinbase_rows_reordered(self):
        def get(url):                                                        # [time, low, high, open, close, volume]
            return [[1766400060, 9, 12, 10, 11, 5], [1766400000, 8, 11, 9, 10, 4]]
        rows = charts.coinbase("BTC-USD", 60, NOW - timedelta(minutes=5), NOW, get)
        self.assertEqual(rows[0], [1766400000, 9, 11, 8, 10, 4])
        self.assertEqual(rows[1][1:5], [10, 12, 9, 11])

    def test_marks_from_robot_and_books(self):
        with tempfile.TemporaryDirectory() as home:
            json.dump(dict(positions={"AAPL": dict(entry=200.0, stop=195.0, target=210.0, opened="2026-12-22T15:35:10+00:00")},
                           trades=[dict(symbol="ORA", market="תל אביב", day="2026-12-21", opened="2026-12-21T15:41:00+00:00",
                                        closed="2026-12-21T15:41:00+00:00", entry=293.0, exit=300.7, exit_reason="close")]),
                      open(os.path.join(home, "robot.json"), "w"))
            os.makedirs(os.path.join(home, "crypto_paper"))
            json.dump(dict(open=[dict(coin="WLD", entry=0.25, entered_at="2026-12-22T11:40:00+00:00", target=0.04, stop=0.08)],
                           closed=[]), open(os.path.join(home, "crypto_paper", "limit.json"), "w"))
            tg = charts.targets(home, NOW)
            ora = tg["ORA.TA"]["marks"]
            self.assertEqual(datetime.fromtimestamp(ora[0]["t"], timezone.utc).hour, 8)      # 10:00 Israel, not the booking time
            self.assertEqual(datetime.fromtimestamp(ora[1]["t"], timezone.utc).strftime("%H:%M"), "15:24")
            self.assertEqual({x["k"] for x in tg["AAPL"]["levels"]}, {"entry", "stop", "target"})
            self.assertAlmostEqual([x for x in tg["WLD-USD"]["levels"] if x["k"] == "target"][0]["v"], 0.26)

    def test_run_writes_index(self):
        with tempfile.TemporaryDirectory() as home:
            json.dump(dict(positions={}, trades=[dict(symbol="ORA", market="תל אביב", day="2026-12-22", opened=None,
                                                      closed=None, entry=293.0, exit=300.7)]),
                      open(os.path.join(home, "robot.json"), "w"))
            json.dump(dict(positions={}, trades=[]), open(os.path.join(home, "x.json"), "w"))
            res = charts.run(home, FakeYahoo(), NOW, budget_sec=30)
            self.assertEqual(res["charts"], 0)                               # a trade without a time is skipped


if __name__ == "__main__":
    unittest.main()


class AgorotTest(unittest.TestCase):
    def test_tel_aviv_agorot_become_shekels(self):
        class Ila(FakeYahoo):
            def _get(self, url, ttl=300):
                js = super()._get(url, ttl)
                js["chart"]["result"][0]["meta"]["currency"] = "ILA"
                return js
        doc = charts.build("ESLT.TA", "ta", None, NOW, yp=Ila())
        self.assertEqual(doc["m5"][0][1:5], [1.0, 1.01, 0.99, 1.005])
