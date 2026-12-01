import os
import tempfile
import unittest
from datetime import date, datetime

import _path  # noqa: F401
from tradinglab.backtest.metrics import bootstrap_ci, evidence, max_drawdown, summarize
from tradinglab.backtest.montecarlo import monte_carlo
from tradinglab.backtest.report import render_html
from tradinglab.backtest.research import research, research_risk
from tradinglab.backtest.runner import backtest, load_series
from tradinglab.data.providers import ProviderError, SyntheticProvider
from tradinglab.engine.engine import EngineConfig
from tradinglab.engine.risk import RiskConfig
from tradinglab.ranking import evidence_factor, score_opportunity, strategy_priority
from tradinglab.scanner import ScanFilters, Scanner, metrics_for

SP = SyntheticProvider(seed=21)
SYMS = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA", "AMD", "META"]


class TestMetrics(unittest.TestCase):
    def test_evidence_grades(self):
        self.assertEqual(evidence([])["grade"], "no_data")
        self.assertEqual(evidence([1.0] * 10)["grade"], "insufficient")
        self.assertEqual(evidence([0.5, 0.6, 0.4] * 20)["grade"], "positive")
        self.assertEqual(evidence([-1, 1.2] * 20)["grade"], "inconclusive")
        self.assertEqual(evidence([-0.5, 0.2] * 20)["grade"], "negative")

    def test_bootstrap_deterministic_and_contains_mean(self):
        xs = [((i * 37) % 11 - 5) / 5 for i in range(80)]
        a, b = bootstrap_ci(xs), bootstrap_ci(xs)
        self.assertEqual(a, b)
        m = sum(xs) / len(xs)
        self.assertLessEqual(a[0], m)
        self.assertGreaterEqual(a[1], m)

    def test_max_drawdown(self):
        self.assertEqual(max_drawdown([100, 120, 90, 130, 100])[0], 30)

    def test_monte_carlo(self):
        mc = monte_carlo([10, -5, 3, -8, 12, -2] * 10, 20000, runs=500)
        self.assertLessEqual(mc["return_p5"], mc["return_p50"])
        self.assertLessEqual(mc["return_p50"], mc["return_p95"])
        self.assertTrue(0 <= mc["prob_loss_pct"] <= 100)
        self.assertEqual(monte_carlo([], 1)["runs"], 0)


class TestResearchAndBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series, _ = load_series(SP, SYMS, "swing", date(2017, 1, 1), date(2025, 11, 28), log=lambda *a: None)
        cls.cfg = EngineConfig(mode="swing")

    def test_research_oos_only(self):
        ev = research(self.series, self.cfg, ["donchian", "rsi2"], folds=4, log=lambda *a: None)
        self.assertTrue(ev["synthetic"])
        first_test = datetime.fromisoformat(ev["folds"][0][0])
        self.assertGreater(first_test, self.series[0].bars[0].time)
        for name in ("donchian", "rsi2"):
            self.assertIn(ev["strategies"][name]["evidence"]["grade"],
                          ("positive", "inconclusive", "negative", "insufficient"))

    def test_research_walkforward_grid_picks_params_per_fold(self):
        ev = research(self.series, self.cfg, ["donchian"], grids={"donchian": {"entry": [20, 55]}}, folds=3,
                      log=lambda *a: None)
        chosen = ev["strategies"]["donchian"]["params_by_fold"]
        self.assertEqual(len(chosen), 3)
        self.assertTrue(all(c["entry"] in (20, 55) for c in chosen))

    def test_research_risk_isolates(self):
        r = research_risk(RiskConfig())
        self.assertGreaterEqual(r.max_positions, 50)
        self.assertEqual(r.min_price, RiskConfig().min_price)

    def test_backtest_report(self):
        bench = SP.daily("SPY", date(2017, 1, 1), date(2025, 11, 28))
        with tempfile.TemporaryDirectory() as d:
            out = backtest(self.series, self.cfg, ["donchian", "rsi2"], bench, out_dir=d)
            for k in ("summary", "trades", "equity", "html"):
                self.assertTrue(os.path.exists(out["paths"][k]))
            with open(out["paths"]["html"], encoding="utf-8") as f:
                page = f.read()
            self.assertIn("נתונים סינתטיים", page)
            self.assertIn('dir="rtl"', page)
        s = out["stats"]
        self.assertTrue(s["synthetic"])
        self.assertEqual(s["benchmark"]["symbol"], "SPY")
        self.assertAlmostEqual(s["end_ils"], s["start_ils"] + s["net_pnl_ils"], places=1)


class TestRanking(unittest.TestCase):
    EV_POS = dict(n=120, grade="positive", mean_r=0.25, ci_low=0.05, ci_high=0.4)
    EV_INC = dict(n=120, grade="inconclusive", mean_r=0.1, ci_low=-0.05, ci_high=0.25)

    def db(self, ev, synthetic=False):
        return dict(synthetic=synthetic, strategies={"rsi2": dict(evidence=ev, by_symbol={"AAPL": dict(n=9, mean_r=0.3)})})

    def test_factors(self):
        self.assertGreater(evidence_factor(self.EV_POS), evidence_factor(self.EV_INC))
        self.assertEqual(evidence_factor(dict(n=10, mean_r=2, ci_low=1)), 0.0)        # too few trades
        self.assertEqual(evidence_factor(self.EV_POS, synthetic=True), 0.0)           # synthetic never counts

    def test_score_and_labels(self):
        a = score_opportunity("rsi2", 0.5, 5e8, "low", self.db(self.EV_POS), "AAPL")
        b = score_opportunity("rsi2", 0.5, 5e8, "low", self.db(self.EV_INC), "AAPL")
        c = score_opportunity("rsi2", 0.5, 5e8, "high", self.db(self.EV_POS), "AAPL")
        d = score_opportunity("rsi2", 0.5, 5e8, "low", None)
        e = score_opportunity("rsi2", 0.5, 5e8, "low", self.db(self.EV_POS, synthetic=True))
        self.assertTrue(a["proven"])
        self.assertFalse(b["proven"])
        self.assertIn("לא הוכח", b["evidence_label"])
        self.assertGreater(a["score"], b["score"])
        self.assertLess(c["score"], a["score"])
        self.assertFalse(d["proven"])
        self.assertFalse(e["proven"])
        self.assertIn("סינתטיים", e["evidence_label"])
        self.assertEqual(a["symbol_history"]["n"], 9)
        self.assertGreater(strategy_priority(self.db(self.EV_POS))("AAPL", "rsi2"), 0)


class TestScanner(unittest.TestCase):
    def test_scan_swing(self):
        data = {s: SP.daily(s, date(2024, 1, 1), date(2025, 11, 28)) for s in SYMS}
        news = {"AAPL": dict(risk_level="high", summary_he="x", earnings_date=None)}
        sc = Scanner(SP, SYMS, ScanFilters(min_avg_dollar_volume=0), news_fn=news.get)
        r = sc.scan_swing(data)
        self.assertTrue(r["synthetic"])
        self.assertEqual(len(r["metrics"]), len(SYMS))
        for o in r["opportunities"]:
            self.assertEqual(o["signal_time"], data[o["symbol"]].bars[-1].time.isoformat())  # signal on LAST bar
            self.assertLess(o["stop"], o["ref_price"])
            self.assertFalse(o["proven"])
        scores = [o["score"] for o in r["opportunities"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_filters_and_errors(self):
        class Broken(SyntheticProvider):
            def daily(self, symbol, start, end):
                if symbol == "BAD":
                    raise ProviderError("down")
                return super().daily(symbol, start, end)
        sc = Scanner(Broken(), ["AAPL", "BAD"], ScanFilters(min_price=10_000))
        data = sc.fetch_daily(date(2025, 11, 28))
        self.assertIn("BAD", sc.errors)
        r = sc.scan_swing(data)
        self.assertEqual(r["passed"], 0)
        self.assertEqual(r["opportunities"], [])

    def test_metrics_for(self):
        m = metrics_for(SP.daily("MSFT", date(2024, 1, 1), date(2025, 11, 28)))
        for k in ("atr_pct", "rsi14", "avg_dollar_volume", "gap_pct", "from_52w_high_pct"):
            self.assertIn(k, m)

    def test_scan_day_freshness_window(self):
        intra = {s: SP.intraday(s, "5m", 5, end=date(2025, 11, 26)) for s in SYMS}
        sc = Scanner(SP, SYMS, ScanFilters(min_avg_dollar_volume=0, min_atr_pct=0))
        wide = sc.scan_day(intra, fresh_minutes=6 * 60)
        narrow = sc.scan_day(intra, fresh_minutes=0)
        self.assertGreaterEqual(len(wide["opportunities"]), len(narrow["opportunities"]))
        for o in wide["opportunities"]:
            last = intra[o["symbol"]].bars[-1].time
            self.assertLessEqual((last - datetime.fromisoformat(o["signal_time"])).total_seconds(), 6 * 3600)

    def test_scan_day(self):
        intra = {s: SP.intraday(s, "5m", 5, end=date(2025, 11, 26)) for s in SYMS[:4]}
        r = Scanner(SP, SYMS[:4], ScanFilters(min_avg_dollar_volume=0, min_atr_pct=0)).scan_day(intra)
        self.assertEqual(r["mode"], "day")
        self.assertEqual(len(r["metrics"]), 4)


if __name__ == "__main__":
    unittest.main()
