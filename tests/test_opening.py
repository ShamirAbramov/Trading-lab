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

    def __init__(self, bars, now=None):
        self.b, self.now = bars, now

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
        if s not in self.b:
            raise RuntimeError("no data")
        return S(bars=[b for b in self.b[s] if self.now is None or b.time <= self.now])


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

    def _setup(self, h):
        opening.save(h, dict(start_ils=20000, cash_ils=20000, closed=[], days={"2026-12-14": dict(watch=[
            dict(symbol="AAA", gap_pct=6.0, price=20.0, pm_volume=500000)])}), OPEN)

    def _data(self, prices, idx_up=True, prev_days=6):
        prev = []
        for k in range(prev_days, 0, -1):                       # earlier sessions: first candles of 50k shares
            prev += series(OPEN - timedelta(days=k), [19.0] * 78, vol=50000)
        today = series(OPEN, prices, vol=400000)
        ix = series(OPEN, [100 + (0.1 if idx_up else -0.2) * k for k in range(len(prices))])
        return {"AAA": prev + today, "SPY": ix, "QQQ": ix}

    def test_fresh_signal_fills_at_the_price_now_then_target(self):
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            # the breakout of the first candle's high happens on candle 1 (09:35-09:40)
            prices = [20.0, 20.3, 20.6, 20.9, 21.3, 21.6, 21.8, 22.0, 22.2, 22.4]
            now = OPEN + timedelta(minutes=10, seconds=30)     # candle 1 just closed; candle 2 is forming
            fy = FakeYahoo(self._data(prices), now)
            msgs = []
            opening.live(h, fy, now, 3.3, lambda t, b, k: msgs.append(t) or True)
            t = opening.load(h)["days"]["2026-12-14"]["trades"]["AAA"]
            self.assertEqual(t["setup"], "orb5")
            self.assertEqual(t["signal_at"], (OPEN + timedelta(minutes=5)).isoformat())
            self.assertEqual(t["detected_at"], now.isoformat())
            self.assertAlmostEqual(t["fill_price"], 20.6 * (1 + opening.SLIP), places=4)   # the newest price, not the old level
            self.assertGreater(t["fill_price"], t["signal_level"])
            self.assertLessEqual(t["risk_ils"], 20000 * opening.RISK + 0.5)               # incl. costs
            fy.now = OPEN + timedelta(minutes=55)
            opening.live(h, fy, fy.now, 3.3, lambda t, b, k: msgs.append(t) or True)
            t = opening.load(h)["days"]["2026-12-14"]["trades"]["AAA"]
            self.assertEqual(t["exit_reason"], "target")
            self.assertGreaterEqual(t["exit_at"], t["fill_at"])
            self.assertEqual(len(msgs), 2)

    def test_no_retroactive_entry(self):
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            prices = [20.0, 20.3, 20.6, 20.9, 21.3, 21.6, 21.8, 22.0]
            now = OPEN + timedelta(minutes=40, seconds=30)     # first run only now: the breakout was 30 min ago
            opening.live(h, FakeYahoo(self._data(prices), now), now, 3.3)
            self.assertFalse(opening.load(h)["days"]["2026-12-14"].get("trades"))

    def test_no_entry_when_index_below_vwap_or_missing(self):
        prices = [20.0, 20.3, 20.6]
        now = OPEN + timedelta(minutes=10, seconds=30)
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            opening.live(h, FakeYahoo(self._data(prices, idx_up=False), now), now, 3.3)
            dd = opening.load(h)["days"]["2026-12-14"]
            self.assertFalse(dd.get("trades"))
            self.assertIn("VWAP", dd["watch"][0]["why_not"])
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            data = self._data(prices)
            data.pop("QQQ")
            opening.live(h, FakeYahoo(data, now), now, 3.3)
            dd = opening.load(h)["days"]["2026-12-14"]
            self.assertFalse(dd.get("trades"))
            self.assertIn("אין נתון", dd["watch"][0]["why_not"])

    def test_no_entry_without_rvol_history_or_with_kill_switch(self):
        prices = [20.0, 20.3, 20.6]
        now = OPEN + timedelta(minutes=10, seconds=30)
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            opening.live(h, FakeYahoo(self._data(prices, prev_days=2), now), now, 3.3)
            self.assertEqual(opening.load(h)["days"]["2026-12-14"]["watch"][0]["why_not"], "אין נתון מחזור יחסי")
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            ks = f"{h}/KILL_SWITCH"
            open(ks, "w").close()
            opening.live(h, FakeYahoo(self._data(prices), now), now, 3.3, kill_switch=ks)
            self.assertIn("מתג", opening.load(h)["days"]["2026-12-14"]["watch"][0]["why_not"])

    def test_novol_variant_enters_without_rvol_and_keeps_its_own_account(self):
        prices = [20.0, 20.3, 20.6]
        now = OPEN + timedelta(minutes=10, seconds=30)
        with tempfile.TemporaryDirectory() as h:
            self._setup(h)
            data = self._data(prices)
            data["AAA"] = [Bar(b.time, b.open, b.high, b.low, b.close, 50000) for b in data["AAA"]]   # RVOL 1.0
            msgs = []
            opening.live(h, FakeYahoo(data, now), now, 3.3, lambda t, b, k: msgs.append((t, k)) or True)
            opening.live(h, FakeYahoo(data, now), now, 3.3, lambda t, b, k: msgs.append((t, k)) or True, variant="novol")
            main = opening.load(h)["days"]["2026-12-14"]
            nv = opening.load(h, "novol")["days"]["2026-12-14"]
            self.assertFalse(main.get("trades"))
            self.assertIn("מחזור יחסי", main["watch"][0]["why_not"])
            self.assertIn("AAA", nv["trades"])                       # same rules, no volume gate
            self.assertEqual(len(msgs), 1)
            self.assertIn("בלי סינון נפח", msgs[0][0])
            self.assertTrue(msgs[0][1].startswith("openingnovol-in-"))
            self.assertEqual(opening.load(h)["cash_ils"], opening.START_ILS)   # the main account is untouched
            self.assertNotIn("מחזור יחסי", nv["watch"][0].get("why_not") or "")

    def test_day_loss_stop_blocks_new_entries(self):
        with tempfile.TemporaryDirectory() as h:
            lost = dict(symbol="X", exit=9.0, pnl_ils=-450.0, size_ils=5000, entry=10.0, shares=1, fx=3.3)
            opening.save(h, dict(start_ils=20000, cash_ils=19550, closed=[], days={"2026-12-14": dict(
                equity_start=20000, trades={"X": lost}, watch=[dict(symbol="AAA", gap_pct=6.0, price=20.0)])}), OPEN)
            now = OPEN + timedelta(minutes=10, seconds=30)
            opening.live(h, FakeYahoo(self._data([20.0, 20.3, 20.6]), now), now, 3.3)
            dd = opening.load(h)["days"]["2026-12-14"]
            self.assertTrue(dd["day_stopped"])
            now2 = OPEN + timedelta(minutes=15, seconds=30)
            opening.live(h, FakeYahoo(self._data([20.0, 20.3, 20.6, 20.9]), now2), now2, 3.3)
            self.assertNotIn("AAA", opening.load(h)["days"]["2026-12-14"]["trades"])

    def test_carry_over_closed_next_day(self):
        with tempfile.TemporaryDirectory() as h:
            t = dict(symbol="OLD", entry=10.0, shares=100, fx=3.3, size_ils=3300.0, fill_at="2026-12-11T15:00:00+00:00",
                     last=10.5, last_at="2026-12-11T20:00:00+00:00")
            opening.save(h, dict(start_ils=20000, cash_ils=16700, closed=[], days={"2026-12-11": dict(trades={"OLD": t})}), OPEN)
            opening.live(h, FakeYahoo({}, OPEN), OPEN + timedelta(minutes=5), 3.3)
            doc = opening.load(h)
            self.assertEqual(doc["days"]["2026-12-11"]["trades"]["OLD"]["exit_reason"], "carry_over")
            self.assertGreater(doc["cash_ils"], 20000 - 1)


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
