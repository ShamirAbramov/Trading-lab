import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab import missed, opening
from tradinglab.core.bars import Bar

# Monday 14.12.2026: New York opens 14:30 UTC
OPEN = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)


def series(start, prices, vol=100000, step=5):
    out, p = [], prices[0]
    for k, c in enumerate(prices):
        out.append(Bar(start + timedelta(minutes=step * k), p, max(p, c) * 1.004, min(p, c) * 0.996, c, vol))
        p = c
    return out


class FakeYahoo:
    BASE = "x/"

    def __init__(self, bars):
        self.b = bars

    def premarket(self, s):
        return {"AAA": dict(price=20.0, gap_pct=6.0, volume=500_000, prev_close=18.87),
                "BIG": dict(price=150.0, gap_pct=8.0, volume=900_000),       # over $100: out
                "THIN": dict(price=12.0, gap_pct=5.0, volume=50_000),        # thin pre-market: out
                "FLAT": dict(price=30.0, gap_pct=1.0, volume=900_000),       # small gap: out
                "NOVOL": dict(price=40.0, gap_pct=4.0, volume=0),            # Yahoo shows no pre-market volume: liquid -> in
                "NOVOLTHIN": dict(price=40.0, gap_pct=9.0, volume=0),        # ...but not liquid enough -> out
                "SPY": dict(price=600.0, gap_pct=0.3, volume=1), "QQQ": dict(price=500.0, gap_pct=0.5, volume=1)}.get(s)

    def _get(self, url, ttl=0):
        raise RuntimeError("no pre-market bars in the test")

    def intraday(self, s, interval, days):
        return S(bars=self.b[s])


class OpeningTest(unittest.TestCase):
    def test_scan_filters_and_brief(self):
        with tempfile.TemporaryDirectory() as h:
            sent = []
            now = OPEN - timedelta(minutes=10)                      # 09:20 ET
            r = opening.scan(h, FakeYahoo({}), ["AAA", "BIG", "THIN", "FLAT", "NOVOL", "NOVOLTHIN"], now,
                             lambda t, b, k: sent.append((t, b)) or True, liq={"NOVOL": 5e8, "NOVOLTHIN": 1e6})
            self.assertEqual(sorted(r["picks"]), ["AAA", "NOVOL"])
            self.assertEqual(len(sent), 1)
            self.assertIn("AAA", sent[0][1])
            self.assertIn("S&P 500", sent[0][1])

    def test_entry_target_and_market_filter(self):
        with tempfile.TemporaryDirectory() as h:
            opening.save(h, dict(start_ils=20000, cash_ils=20000, closed=[], days={"2026-12-14": dict(watch=[
                dict(symbol="AAA", gap_pct=6.0, price=20.0, pm_volume=500000)])}), OPEN)
            prev = series(OPEN - timedelta(days=1), [19.0] * 78, vol=50000)
            # first candle 20.0->20.1, then a break of its high and a run to the target
            today = series(OPEN, [20.0, 20.1, 20.25, 20.4, 20.6, 20.9, 21.2, 21.4, 21.5, 21.6], vol=400000)
            up = series(OPEN, [100 + 0.1 * k for k in range(10)])
            fy = FakeYahoo({"AAA": prev + today, "SPY": up, "QQQ": up})
            msgs = []
            r = opening.live(h, fy, OPEN + timedelta(minutes=60), 3.3, lambda t, b, k: msgs.append(t) or True)
            doc = opening.load(h)
            t = doc["days"]["2026-12-14"]["trades"]["AAA"]
            self.assertEqual(t["setup"], "orb5")
            self.assertEqual(t["exit_reason"], "target")
            self.assertLessEqual(t["risk_ils"], 20000 * 0.005 + 1)    # 0.5% of the account
            self.assertGreater(t["pnl_ils"], 0)
            self.assertEqual(len(msgs), 2)                             # entry + exit
            self.assertEqual(r["new_alerts"], 2)

    def test_no_entry_when_index_below_vwap(self):
        with tempfile.TemporaryDirectory() as h:
            opening.save(h, dict(start_ils=20000, cash_ils=20000, closed=[], days={"2026-12-14": dict(watch=[
                dict(symbol="AAA", gap_pct=6.0, price=20.0, pm_volume=500000)])}), OPEN)
            prev = series(OPEN - timedelta(days=1), [19.0] * 78, vol=50000)
            today = series(OPEN, [20.0, 20.1, 20.25, 20.4, 20.6, 20.9], vol=400000)
            down = series(OPEN, [100 - 0.2 * k for k in range(6)])
            fy = FakeYahoo({"AAA": prev + today, "SPY": down, "QQQ": down})
            opening.live(h, fy, OPEN + timedelta(minutes=35), 3.3)
            dd = opening.load(h)["days"]["2026-12-14"]
            self.assertFalse(dd.get("trades"))
            self.assertIn("VWAP", dd["watch"][0]["why_not"])


class SecondSourceTest(unittest.TestCase):
    def test_alpaca_volume_fills_yahoo_zero(self):
        class A:
            available = True

            def bars(self, syms, tf, start, end, feed="sip"):
                t = OPEN - timedelta(minutes=60)
                return {s: [Bar(t, 40, 40.3, 40, 40.2, 300000)] for s in syms if s == "NOVOLTHIN"}
        with tempfile.TemporaryDirectory() as h:
            now = OPEN - timedelta(minutes=10)
            r = opening.scan(h, FakeYahoo({}), ["NOVOLTHIN"], now, None, liq={}, alpaca=A())
            self.assertEqual(r["picks"], ["NOVOLTHIN"])                # 300k real pre-market shares: passes
            w = opening.load(h)["days"]["2026-12-14"]["watch"][0]
            self.assertEqual(w["pm_volume"], 300000)
            self.assertEqual(w["price_check"], 0.5)                     # Alpaca 40.2 vs Yahoo 40.0


class MissedTest(unittest.TestCase):
    def test_movers_caught_and_all_signals(self):
        prev = series(OPEN - timedelta(days=1), [19.0] * 78, vol=500000)
        run = series(OPEN, [20.0, 20.1, 20.3, 20.6, 21.0, 21.4, 21.8, 22.0, 22.1, 22.2, 22.3, 22.4, 22.5], vol=500000)
        flat = series(OPEN, [50.0] * 13, vol=500000)
        doc = missed.analyse("us", date(2026, 12, 14), {"AAA": prev + run, "FLAT": series(OPEN - timedelta(days=1), [50.0] * 78, vol=500000) + flat},
                             {"AAA": "קנייה"})
        self.assertEqual(doc["movers"][0]["symbol"], "AAA")
        self.assertIsNotNone(doc["movers"][0]["caught"])
        self.assertEqual(doc["movers"][0]["robot"], "קנייה")
        self.assertGreaterEqual(doc["summary"]["all_signals"], 1)
        t, b = missed.phone_text(doc)
        self.assertIn("ניו יורק", t)


if __name__ == "__main__":
    unittest.main()
