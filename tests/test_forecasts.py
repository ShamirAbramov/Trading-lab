import tempfile
import unittest
from datetime import datetime, timezone

from tradinglab import forecasts, tracking

RAW = {
    "target": {"consensusOverview": {"lowPriceTarget": 261.0, "highPriceTarget": 425.0, "priceTarget": 349.81,
                                     "buy": 15, "sell": 6, "hold": 7}},
    "forecast": {"quarterlyForecast": {"rows": [{"fiscalEnd": "Dec 2026", "consensusEPSForecast": 2.94, "up": 2, "down": 0}]},
                 "yearlyForecast": {"rows": [{"fiscalEnd": "Sep 2027", "consensusEPSForecast": 9.45, "up": 2, "down": 1}]}},
    "momentum": {"changeInConsensus": {"monthData": {"qtrMean": 2.80}, "currentData": {"qtrMean": 2.94}}},
    "surprise": {"earningsSurpriseTable": {"rows": [
        {"dateReported": "11/2/2026", "percentageSurprise": "3.54"}, {"percentageSurprise": "1.6"},
        {"percentageSurprise": "4.69"}, {"percentageSurprise": "7.17"}]}},
}


class ForecastsTest(unittest.TestCase):
    def test_analyze_full(self):
        a = forecasts.analyze(RAW, 300.0)
        self.assertEqual(a["analysts"], 28)
        self.assertEqual(a["consensus"], "קנייה" if 15 / 28 >= 0.6 else "החזקה")
        self.assertAlmostEqual(a["upside_pct"], 16.6, places=1)
        self.assertEqual((a["revisions_up"], a["revisions_down"]), (4, 1))
        self.assertEqual(a["beats"], 4)
        self.assertEqual(a["eps_change_1m_pct"], 5.0)
        self.assertIn("revisions_up", a["tags"])
        self.assertIn("last_inline", a["tags"])
        self.assertTrue(a["lines"] and a["summary"])

    def test_no_coverage_small_cap(self):
        a = forecasts.analyze({"target": None, "ratings": None, "forecast": {"quarterlyForecast": None}, "surprise": None}, 3.0)
        self.assertEqual(a["tags"], ["no_coverage"])
        self.assertIn("אין כיסוי", a["lines"][0])

    def test_apply_never_raises_and_tags_tracked(self):
        class BadHttp:
            def get(self, *a, **k):
                raise OSError("offline")
        opps = [dict(symbol="AAA", score=50.0, ref_price=10.0)]
        got = forecasts.apply(opps, BadHttp())
        self.assertIn("AAA", got)
        self.assertEqual(opps[0]["score"], 50.0)            # no weight until our own test supports it
        self.assertIn("f:no_coverage", tracking._ctx_tags(opps[0]))

    def test_save_merges(self):
        home = tempfile.mkdtemp()
        now = datetime(2026, 12, 7, 15, tzinfo=timezone.utc)
        forecasts.save(home, {"A": {"summary": "x", "tags": []}}, now)
        forecasts.save(home, {"B": {"summary": "y", "tags": []}}, now)
        from tradinglab.core.io import read_json
        import os
        self.assertEqual(set(read_json(os.path.join(home, "forecasts.json"))["stocks"]), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
