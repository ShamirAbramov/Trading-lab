import json
import tempfile
import unittest
from datetime import date, datetime, timezone

from tradinglab import context, tracking

NOW = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)      # Wed 2 Dec 2026, 10:00 ET


class Http:
    def __init__(self, by_url):
        self.by_url = by_url

    def get(self, url, headers=None, ttl=0):
        for k, v in self.by_url.items():
            if k in url:
                return json.dumps(v).encode()
        raise OSError("404")


def opp(sym, score=50.0):
    return dict(symbol=sym, strategy="donchian", strategy_he="x", signal_time=NOW.isoformat(), ref_price=10, stop=9,
                target=None, score=score, agree_n=2, ai_prob=0.6)


class ContextTest(unittest.TestCase):
    def test_calendars(self):
        http = Http({"earnings?date=2026-12-03": {"data": {"rows": [{"symbol": "AAA", "time": "time-after-hours"}]}},
                     "earnings?date=2026-12-01": {"data": {"rows": [{"symbol": "BBB", "time": "time-after-hours"}]}},
                     "economicevents": {"data": {"rows": [
                         {"country": "United States", "eventName": "CPI (YoY)", "gmt": "13:30"},
                         {"country": "Japan", "eventName": "CPI", "gmt": "23:30"},
                         {"country": "United States", "eventName": "Redbook", "gmt": "13:55"}]}}})
        er = context.earnings(http, date(2026, 12, 2))
        self.assertEqual(er["AAA"]["date"], "2026-12-03")
        self.assertEqual(er["BBB"]["when"], "after")
        ec = context.economic(http, date(2026, 12, 2))
        self.assertEqual([e["he"] for e in ec], ["מדד המחירים לצרכן (אינפלציה)"])

    def test_apply_tags_and_caps(self):
        ctx = dict(day="2026-12-02", updated=NOW.isoformat(), earnings={"AAA": dict(date="2026-12-03", when="after"), "BBB": dict(date="2026-12-01", when="after")},
                   economic=[dict(he="החלטת ריבית בארה\"ב")])
        news = {"BBB": dict(as_of=NOW.isoformat(), headlines=[dict(time="2026-12-02T12:00:00+00:00", sentiment=0.6, title="beat")])}
        swing = [opp("AAA"), opp("BBB"), opp("CCC")]
        context.apply(swing, "swing", ctx, lambda s: news.get(s), NOW)
        by = {o["symbol"]: o for o in swing}
        self.assertEqual(by["AAA"]["earnings_in"], 1)
        self.assertEqual(by["AAA"]["score"], 35.0)                      # report tomorrow -> -15 for swing
        self.assertTrue(by["BBB"]["earnings_calendar_watch"])
        self.assertNotIn("live_catalyst", by["BBB"])
        self.assertIn("חדשות חיוביות היום", by["BBB"]["live_tags"])
        self.assertNotIn("live_tags", by["CCC"])
        day = [opp("BBB")]
        context.apply(day, "day", ctx, lambda s: news.get(s), NOW)
        self.assertEqual(day[0]["score"], 53.0)                         # calendar only: no +5, valid news +3
        self.assertTrue(any("ריבית" in t for t in day[0]["live_tags"]))

    def test_news_requires_available_report_and_published_headline(self):
        valid = dict(title="Known", time="2026-12-02T16:00:00+02:00", sentiment=0.4, url="https://example.test/x")
        future = dict(title="Future", time="2026-12-02T15:01:00Z", sentiment=1.0)
        naive = dict(title="Naive", time="2026-12-02T12:00:00", sentiment=-1.0)
        duplicated = dict(valid, title=" known ", sentiment=0.9)
        for bad_asof in (None, "2026-12-02T15:01:00Z", "2026-12-02T12:00:00"):
            with self.subTest(bad_asof=bad_asof):
                self.assertIsNone(context.news_today(lambda _: dict(as_of=bad_asof, headlines=[valid]), "X", NOW))
        result = context.news_today(lambda _: dict(as_of=NOW.isoformat(), headlines=[valid, future, naive, duplicated]),
                                    "X", NOW)
        self.assertEqual(result, dict(n=1, sentiment=0.4, top="Known"))

    def test_stale_or_future_calendar_cannot_promote_or_penalize(self):
        for update in ("2026-12-02T11:59:59Z", "2026-12-02T15:00:01Z", None):
            with self.subTest(update=update):
                o = opp("AAA")
                context.apply([o], "swing", dict(day="2026-12-02", updated=update,
                              earnings={"AAA": dict(date="2026-12-03", when="after")}), None, NOW)
                self.assertEqual(o["score"], 50)
                self.assertNotIn("earnings_in", o)

    def test_calendar_watch_distinct_from_verified_catalyst(self):
        o = opp("AAA")
        ctx = dict(day="2026-12-02", updated=NOW.isoformat(),
                   earnings={"AAA": dict(date="2026-12-02", when="pre")})
        context.apply([o], "day", ctx, None, NOW)
        self.assertEqual(o["score"], 50)
        self.assertNotIn("live_catalyst", o)
        self.assertIn("earnings_calendar_watch", tracking._ctx_tags(o))
        self.assertNotIn("catalyst", tracking._ctx_tags(o))

    def test_track_record_measures_context(self):
        home = tempfile.mkdtemp()
        o = opp("AAA")
        o["live_catalyst"] = "earnings"
        tracking.record(home, "swing", [o], NOW)
        r = tracking.load(home, "swing")[0]
        self.assertEqual(set(r["ctx"]), {"agree2+", "ai_hi", "catalyst"})
        r.update(status="closed", ret_final=2.0)
        s = tracking.summary([r])
        self.assertEqual(s["by_tag"]["catalyst"]["avg_ret_pct"], 2.0)

    def test_blackout_from_calendar(self):
        home = tempfile.mkdtemp()
        import os
        os.makedirs(os.path.join(home, "market"))
        json.dump(dict(earnings={"AAA": dict(date="2026-12-03", when="after")}), open(os.path.join(home, "market", "context.json"), "w"))
        fn = context.earnings_blackout_fn(home)
        self.assertTrue(fn("AAA", date(2026, 12, 2)))
        self.assertFalse(fn("AAA", date(2026, 11, 25)))
        self.assertFalse(fn("ZZZ", date(2026, 12, 2)))


if __name__ == "__main__":
    unittest.main()
