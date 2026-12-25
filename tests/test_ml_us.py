"""New York ML (shadow): the radar replay uses the live rules and only bars up to the break, the archive grows without
duplicates, and the walk-forward test finds a real pattern but not noise."""
import random
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import ml_us
from tradinglab.core.bars import Bar

UTC = timezone.utc
OPEN = datetime(2026, 12, 8, 14, 30, tzinfo=UTC)          # Tuesday 9:30 New York


def session(drift=0.002, n=78):
    bars, p = [], 100.0
    for i in range(n):
        o = p
        p = p * (1 + drift)
        bars.append(Bar(OPEN + timedelta(minutes=5 * i), o, p * 1.001, o * 0.999, p, 300_000))
    return bars


DF = dict(prev_close=97.0, prev_ret=1.0, vol20=2.0, log_dollar_vol=8.0, adv=2_000_000)


class MlUsTest(unittest.TestCase):
    def setUp(self):
        self._k = ml_us.KINDS
        ml_us.KINDS = ("logit",)                      # speed: the boosted model is tested in test_ml_gbm

    def tearDown(self):
        ml_us.KINDS = self._k

    def test_replay_finds_breakouts_with_live_rules(self):
        rows = ml_us.replay_day(session(), DF, {})
        self.assertTrue(rows)
        r = rows[0]
        self.assertEqual(set(r["x"]), set(ml_us.FEATS))
        self.assertGreaterEqual(r["x"]["change_pct"], 2.0)            # radar.MIN_UP_PCT
        self.assertGreaterEqual(r["x"]["rvol"], 1.5)                  # radar.MIN_RVOL
        self.assertEqual(r["y"], 1 if r["R"] > 0 else 0)

    def test_features_ignore_bars_after_the_break(self):
        a = ml_us.replay_day(session(), DF, {})
        b = session()
        k = next(i for i, x in enumerate(b) if x.time.isoformat() == a[0]["t"])
        crash = b[:k + 1] + [Bar(x.time, x.open * 0.5, x.open * 0.5, x.open * 0.4, x.open * 0.45, x.volume) for x in b[k + 1:]]
        c = ml_us.replay_day(crash, DF, {})
        self.assertEqual(a[0]["x"], c[0]["x"])                        # same features
        self.assertLess(c[0]["R"], a[0]["R"])                         # only the outcome changed

    def test_no_label_when_a_bar_is_missing_before_the_exit(self):
        """Codex 19.12: with the bar that touched the stop missing, the replay read a loss as a win.
        A gap between the entry and the exit (or the close) now drops the row; the full day keeps it."""
        full = session()
        a = ml_us.replay_day(full, DF, {})
        k = next(i for i, x in enumerate(full) if x.time.isoformat() == a[0]["t"])
        holed = full[:k + 2] + full[k + 3:]                          # one bar gone right after the entry
        b = ml_us.replay_day(holed, DF, {})
        self.assertNotIn(a[0]["t"], [r["t"] for r in b])
        short = full[:-3]                                             # the day stops 15 minutes before the close
        c = ml_us.replay_day(short, DF, {})
        self.assertTrue(all(r["R"] in [x["R"] for x in a] for r in c))  # nothing with a made-up time exit

    def test_no_label_when_two_bars_share_a_time(self):
        """Codex 20.12: two bars at one time after the entry, one through the stop and one through the target,
        gave a loss in one order and a win in the other. Either order now gives no label for that day."""
        full = session()
        a = ml_us.replay_day(full, DF, {})
        self.assertTrue(a)
        k = next(i for i, x in enumerate(full) if x.time.isoformat() == a[0]["t"])
        nx = full[k + 1]
        down = Bar(nx.time, nx.open, nx.open * 1.001, nx.open * 0.90, nx.open, nx.volume)
        up = Bar(nx.time, nx.open, nx.open * 1.10, nx.open * 0.999, nx.open, nx.volume)
        for pair in ((down, up), (up, down)):
            day = full[:k + 1] + list(pair) + full[k + 2:]
            self.assertEqual(ml_us.replay_day(day, DF, {}), [])
        back = full[:k + 2] + [full[k]] + full[k + 2:]                 # an older bar again, out of order
        self.assertEqual(ml_us.replay_day(back, DF, {}), [])
        for off in (timedelta(seconds=1), timedelta(microseconds=1)):  # Codex 20.12: one second apart, in UTC
            late = Bar(nx.time + off, up.open, up.high, up.low, up.close, up.volume)
            for pair in ((down, late), (Bar(nx.time, *[getattr(up, f) for f in ("open", "high", "low", "close", "volume")]),
                                        Bar(nx.time + off, down.open, down.high, down.low, down.close, down.volume))):
                day = full[:k + 1] + list(pair) + full[k + 2:]
                self.assertEqual(ml_us.replay_day(day, DF, {}), [])

    def test_merge_no_duplicates(self):
        r1 = dict(symbol="A", t="2026-12-08T15:00:00+00:00", day="2026-12-08")
        r2 = dict(symbol="A", t="2026-12-09T15:00:00+00:00", day="2026-12-09")
        self.assertEqual(len(ml_us.merge([r1, r2], [dict(r2)])), 2)

    def _rows(self, pattern, seed):
        rnd = random.Random(seed)
        rows, d0 = [], datetime(2026, 1, 5, tzinfo=UTC)
        for i in range(2400):
            day = (d0 + timedelta(days=i // 30)).date().isoformat()
            x = {k: rnd.gauss(0, 1) for k in ml_us.FEATS}
            good = (x["rvol"] > 0) if pattern else rnd.random() < 0.5
            if rnd.random() < 0.15:
                good = not good
            R = rnd.uniform(0.2, 2) if good else -1.0
            rows.append(dict(symbol=f"S{i % 50}", t=f"{day}T15:{i % 60:02d}:00", day=day, x=x, R=R, y=1 if R > 0 else 0))
        return rows

    def test_walk_forward_pattern_vs_noise(self):
        now = datetime(2026, 12, 13, tzinfo=UTC)
        good = ml_us.build(self._rows(True, 1), now)
        self.assertTrue(good["active"])
        self.assertGreater(good["walk_forward"]["auc"], 0.7)
        self.assertFalse(ml_us.build(self._rows(False, 2), now)["active"])


if __name__ == "__main__":
    unittest.main()


class AlpacaTest(unittest.TestCase):
    def _bar(self, t, p):
        return {"t": t, "o": p, "h": p * 1.001, "l": p * 0.999, "c": p, "v": 1000}

    def test_data_host_only_pages_and_key_in_header(self):
        from tradinglab.data import alpaca
        seen = []

        def transport(url, headers):
            seen.append((url, headers))
            if "page_token" not in url:
                return {"bars": {"AAA": [self._bar("2024-03-04T14:30:00Z", 10.0)]}, "next_page_token": "x1"}
            return {"bars": {"AAA": [self._bar("2024-03-04T14:35:00Z", 10.1)], "BBB": [self._bar("2024-03-04T14:30:00Z", 5.0)]},
                    "next_page_token": None}
        a = alpaca.AlpacaData("kid", "sec", transport=transport, sleep=lambda s: None)
        out = a.bars(["AAA", "BBB"], "5Min", datetime(2024, 3, 4, tzinfo=UTC), datetime(2024, 3, 5, tzinfo=UTC))
        self.assertEqual([b.close for b in out["AAA"]], [10.0, 10.1])
        self.assertEqual(len(out["BBB"]), 1)
        for url, h in seen:
            self.assertTrue(url.startswith("https://data.alpaca.markets/v2/stocks/bars?"))   # market data, never trading
            self.assertNotIn("sec", url)
            self.assertEqual(h["APCA-API-SECRET-KEY"], "sec")
        self.assertFalse(alpaca.AlpacaData("", "", transport=transport).available)

    def test_falls_back_to_iex_without_sip(self):
        from tradinglab.data import alpaca
        feeds = []

        def transport(url, headers):
            feeds.append("sip" if "feed=sip" in url else "iex")
            if "feed=sip" in url:
                raise alpaca.AlpacaError("HTTP 403")
            return {"bars": {"AAA": [self._bar("2024-03-04T14:30:00Z", 10.0)]}}
        out = alpaca.AlpacaData("k", "s", transport=transport, sleep=lambda s: None).bars(
            ["AAA"], "5Min", datetime(2024, 3, 4, tzinfo=UTC), datetime(2024, 3, 5, tzinfo=UTC), allow_iex_fallback=True)
        self.assertEqual(feeds, ["sip", "iex"])
        self.assertEqual(out.feed, "iex")
        self.assertEqual(out.adjustment, "split")
        self.assertEqual(len(out["AAA"]), 1)


class BackfillTest(unittest.TestCase):
    setUp, tearDown = MlUsTest.setUp, MlUsTest.tearDown

    def test_backfill_quarters_into_shards(self):
        import tempfile
        from tradinglab.core.io import write_json

        class FakeData:
            available = True

            def bars(self, symbols, tf, start, end):
                out = {}
                for s in symbols:
                    bars, d = [], start
                    while d < end:
                        if d.weekday() < 5:
                            if tf == "1Day":
                                bars.append(Bar(d.replace(hour=5), 97.0, 98, 96, 97.0, 2_000_000))
                            else:
                                o = d.replace(hour=14, minute=30)
                                p = 100.0
                                for i in range(78):
                                    q = p * 1.002
                                    bars.append(Bar(o + timedelta(minutes=5 * i), p, q * 1.001, p * 0.999, q, 300_000))
                                    p = q
                        d += timedelta(days=1)
                    out[s] = bars
                return out
        with tempfile.TemporaryDirectory() as h:
            os = __import__("os")
            os.makedirs(os.path.join(h, "ml_us"))
            write_json(os.path.join(h, "ml_us", "meta.json"), {"symbols": ["AAA"], "backfilled_to": "2016-07-01"})
            r = ml_us.backfill(h, FakeData(), now=datetime(2026, 12, 13, tzinfo=UTC), log=lambda *a: None, chunks=3)
            self.assertTrue(r["done"])                                   # stops at 2016-01-04
            self.assertEqual(r["backfilled_to"], "2016-01-04")
            rows = ml_us.load_rows(h)
            self.assertEqual(len(rows), r["rows"])
            self.assertTrue(rows and all(x["src"] == "alpaca" for x in rows))
            self.assertTrue(os.path.exists(os.path.join(h, "ml_us", "rows-2016Q1.json.gz")))
            ml_us.save_rows(h, rows)                                     # unchanged rows: files stay as they are
            self.assertEqual(len(ml_us.load_rows(h)), len(rows))
