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
        ctx = dict(earnings={"AAA": dict(date="2026-12-03", when="after"), "BBB": dict(date="2026-12-01", when="after")},
                   economic=[dict(he="החלטת ריבית בארה\"ב")])
        news = {"BBB": dict(headlines=[dict(time="2026-12-02T12:00:00+00:00", sentiment=0.6, title="beat")])}
        swing = [opp("AAA"), opp("BBB"), opp("CCC")]
        context.apply(swing, "swing", ctx, lambda s: news.get(s), NOW)
        by = {o["symbol"]: o for o in swing}
        self.assertEqual(by["AAA"]["earnings_in"], 1)
        self.assertEqual(by["AAA"]["score"], 35.0)                      # report tomorrow -> -15 for swing
        self.assertEqual(by["BBB"]["live_catalyst"], "earnings")
        self.assertIn("חדשות חיוביות היום", by["BBB"]["live_tags"])
        self.assertNotIn("live_tags", by["CCC"])
        day = [opp("BBB")]
        context.apply(day, "day", ctx, lambda s: news.get(s), NOW)
        self.assertEqual(day[0]["score"], 58.0)                         # catalyst +5, positive news +3 (cap 8)
        self.assertTrue(any("ריבית" in t for t in day[0]["live_tags"]))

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
