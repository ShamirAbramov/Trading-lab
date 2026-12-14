"""Tests for the manager-branch fixes: honest evidence grading, live-track gap fills, expiry, watchdog."""
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import tracking
from tradinglab.backtest.metrics import evidence
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar
from tradinglab.ranking import evidence_factor

UTC = timezone.utc


class S:
    def __init__(self, bars):
        self.bars = bars


def daily(ohlc, start=date(2026, 6, 1)):
    out, d = [], start
    for o, h, l, c in ohlc:
        while not cal.is_trading_day(d):
            d += timedelta(days=1)
        out.append(Bar(cal.session(d)[0], o, h, l, c, 1e6))
        d += timedelta(days=1)
    return out


def opp(sym, t, stop, target, strat="donchian"):
    return dict(symbol=sym, strategy=strat, strategy_he="x", signal_time=t.isoformat(), ref_price=100,
                stop=stop, target=target, proven=False, evidence_grade="inconclusive", score=50)


class EvidenceTest(unittest.TestCase):
    def test_week_clustering_widens_ci(self):
        # 40 weeks; inside each week 20 trades share one market outcome (highly correlated)
        rs, times = [], []
        t0 = datetime(2024, 1, 2, 15, tzinfo=UTC)
        for w in range(40):
            out = 0.5 if w % 3 else -0.7
            for k in range(20):
                rs.append(out + 0.01 * (k % 3))
                times.append(t0 + timedelta(weeks=w, hours=k % 5))
        iid = evidence(rs)
        blk = evidence(rs, times)
        self.assertEqual(blk["method"], "week-block")
        self.assertEqual(blk["n_clusters"], 40)
        self.assertEqual(iid["mean_r"], blk["mean_r"])                 # point estimate unchanged
        self.assertGreater(iid["ci_low"], blk["ci_low"])                # honest interval is wider
        self.assertGreater(blk["ci_high"] - blk["ci_low"], 3 * (iid["ci_high"] - iid["ci_low"]))

    def test_multiple_testing_downgrades_marginal_winner(self):
        import random
        rng = random.Random(7)
        rs = [rng.gauss(0.12, 1.0) for _ in range(400)]                # marginal edge
        one = evidence(rs, n_tests=1)
        many = evidence(rs, n_tests=24)
        self.assertLessEqual(many["ci_low_adj"], one["ci_low_adj"])
        self.assertEqual(many["ci_low"], one["ci_low"])                 # display interval unchanged
        self.assertEqual(one["grade"], "positive")                     # significant if it were the only test...
        self.assertEqual(many["grade"], "inconclusive")                 # ...but not after testing 24 strategies
        strong = evidence([0.5, 0.6, 0.4] * 40, n_tests=24)
        self.assertEqual(strong["grade"], "positive")                   # a real edge survives the correction
        self.assertLess(strong["p_boot"], 0.01)

    def test_ranking_uses_adjusted_bound(self):
        ev = dict(n=200, mean_r=0.2, ci_low=0.05, ci_low_adj=-0.02)
        full = dict(ev, ci_low_adj=0.01)
        self.assertAlmostEqual(evidence_factor(ev), evidence_factor(full) * 0.4)
        legacy = dict(n=200, mean_r=0.2, ci_low=0.05)                   # old evidence files still work
        self.assertAlmostEqual(evidence_factor(legacy), evidence_factor(full))

    def test_research_passes_family_size(self):
        from tradinglab.backtest.research import research
        from tradinglab.data.providers import SyntheticProvider
        from tradinglab.engine.engine import EngineConfig
        p = SyntheticProvider(seed=3)
        series = [p.daily(s, date(2019, 1, 1), date(2024, 12, 31)) for s in ("AAA", "BBB", "CCC")]
        ev = research(series, EngineConfig(mode="swing"), ["sma_cross", "donchian"], log=lambda *a: None)
        for s in ev["strategies"].values():
            if s["evidence"]["n"]:
                self.assertEqual(s["evidence"]["n_tests"], 2)
                self.assertEqual(s["evidence"]["method"], "week-block")


class TrackingFixTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()

    def test_gap_through_stop_fills_at_open(self):
        bars = daily([(100, 101, 99, 100), (100, 101, 99, 100), (80, 82, 78, 81)])
        now = datetime(2026, 6, 10, tzinfo=UTC)
        tracking.record(self.home, "swing", [opp("AAA", bars[0].time, 90, 120)], now)
        tracking.update(self.home, "swing", {"AAA": S(bars)}, now)
        r = tracking.load(self.home, "swing")[0]
        self.assertEqual(r["outcome"], "stop")
        self.assertEqual(r["exit"], 80)                                 # not the 90 stop: the open gapped below it
        self.assertEqual(r["ret_final"], -20.15)                          # -20% gross, net of 0.15% costs

    def test_gap_above_target_fills_at_open(self):
        bars = daily([(100, 101, 99, 100), (100, 101, 99, 100), (130, 131, 128, 130)])
        now = datetime(2026, 6, 10, tzinfo=UTC)
        tracking.record(self.home, "swing", [opp("AAA", bars[0].time, 90, 120)], now)
        tracking.update(self.home, "swing", {"AAA": S(bars)}, now)
        self.assertEqual(tracking.load(self.home, "swing")[0]["exit"], 130)

    def test_unresolvable_records_expire_and_do_not_count(self):
        bars = daily([(100, 101, 99, 100)] * 3)
        tracking.record(self.home, "swing", [opp("GONE", bars[0].time, 90, 120)], datetime(2026, 6, 2, tzinfo=UTC))
        tracking.update(self.home, "swing", {}, datetime(2026, 6, 20, tzinfo=UTC))
        self.assertEqual(tracking.load(self.home, "swing")[0]["status"], "waiting")
        s = tracking.update(self.home, "swing", {}, datetime(2026, 8, 1, tzinfo=UTC))
        r = tracking.load(self.home, "swing")[0]
        self.assertEqual((r["status"], r["outcome"]), ("expired", "no_entry"))
        self.assertEqual(s["closed"], 0)
        # day signal on the last bar of the session: no later bar that day -> expires the next day
        d = date(2026, 6, 3)
        last = cal.session(d)[1] - timedelta(minutes=5)
        tracking.record(self.home, "day", [opp("LATE", last, 90, 120, "orb")], datetime(2026, 6, 3, 20, tzinfo=UTC))
        tracking.update(self.home, "day", {}, datetime(2026, 6, 4, 13, tzinfo=UTC))
        self.assertEqual(tracking.load(self.home, "day")[0]["status"], "waiting")
        tracking.update(self.home, "day", {}, datetime(2026, 6, 5, 13, tzinfo=UTC))
        self.assertEqual(tracking.load(self.home, "day")[0]["status"], "expired")


class WatchdogTest(unittest.TestCase):
    def site(self, built, day_ok=None, swing_ok=None, live=None, channels=("ntfy",), fails=0):
        return dict(overview=dict(built=built.isoformat(), kill_switch=False,
                                  health=dict(day=dict(last_ok=(day_ok or built).isoformat(), fails=fails, error="X"),
                                              swing=dict(last_ok=(swing_ok or built).isoformat(), fails=0))),
                    settings=dict(alerts=dict(channels=list(channels))),
                    market_live=dict(updated=(live or built).isoformat()))

    def codes(self, fs):
        return sorted(f["code"] for f in fs)

    def test_healthy_off_hours_and_in_session(self):
        from tradinglab.watchdog import assess, worst
        now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)                     # Saturday
        runs = [dict(status="in_progress", run_started_at=(now - timedelta(hours=2)).isoformat())]
        self.assertEqual(assess(now, runs, self.site(now - timedelta(minutes=40))), [])
        now = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)                     # Wednesday 11:00 ET
        fs = assess(now, runs, self.site(now - timedelta(minutes=6)))
        self.assertEqual(worst(fs), "ok")

    def test_dead_chain_and_stale_site(self):
        from tradinglab.watchdog import assess, worst
        now = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)
        runs = [dict(status="completed", conclusion="failure", updated_at="2026-12-03T12:00:00Z")]
        fs = assess(now, runs, self.site(now - timedelta(hours=3)))
        self.assertIn("chain_dead", self.codes(fs))
        self.assertIn("site_stale", self.codes(fs))
        self.assertIn("day_scan_stale", self.codes(fs))
        self.assertEqual(worst(fs), "critical")
        fs = assess(now, None, dict(overview=None))                         # nothing readable
        self.assertEqual(self.codes(fs), ["runs_unknown", "site_missing"])

    def test_failures_and_config(self):
        from tradinglab.watchdog import assess
        now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
        runs = [dict(status="queued", created_at=(now - timedelta(minutes=45)).isoformat())]
        fs = assess(now, runs, self.site(now - timedelta(minutes=10), channels=(), fails=3))
        self.assertEqual(self.codes(fs), ["day_failing", "no_alert_channel", "run_queued"])

    def test_issue_lifecycle(self):
        from tradinglab.watchdog import assess, issue_action, report_md
        now = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)
        ok_runs = [dict(status="in_progress", run_started_at=now.isoformat())]
        healthy = assess(now, ok_runs, self.site(now))
        stale = assess(now, ok_runs, self.site(now - timedelta(minutes=35), day_ok=now))
        dead = assess(now, [], self.site(now - timedelta(minutes=35), day_ok=now))
        self.assertEqual(issue_action(None, healthy), "none")
        self.assertEqual(issue_action(None, stale), "open")
        body = report_md(now, stale)
        self.assertEqual(issue_action(body, stale), "update")              # same incident: no new notification
        self.assertEqual(issue_action(body, dead), "comment")              # new critical problem: notify again
        self.assertEqual(issue_action(body, healthy), "close")

    def test_cli_end_to_end(self):
        import json, os
        from tradinglab import watchdog
        for k in ("NTFY_TOPIC", "TELEGRAM_BOT_TOKEN"):                    # never reach a real phone from tests
            os.environ.pop(k, None)
        d = tempfile.mkdtemp()
        now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
        for k, v in self.site(now - timedelta(minutes=5)).items():
            with open(os.path.join(d, k + ".json"), "w") as f:
                json.dump(v, f)
        with open(os.path.join(d, "runs.json"), "w") as f:
            json.dump(dict(workflow_runs=[]), f)
        out = os.path.join(d, "res.json")
        watchdog.main(["--site", d, "--runs", os.path.join(d, "runs.json"), "--out", out, "--now", now.isoformat()])
        with open(out) as f:
            res = json.load(f)
        self.assertTrue(res["restart"])
        self.assertEqual(res["issue_action"], "open")


if __name__ == "__main__":
    unittest.main()


class DriftTest(unittest.TestCase):
    def test_drift_warning_and_multiplier_cap(self):
        from tradinglab import manager, tase
        g = manager.grade("tase", [-0.5, 0.3] * 15)                 # mean -0.1 vs +0.13 expected, 30 trades
        self.assertTrue(g["drift"])
        self.assertIn("סוטה מהבדיקה", g["reason"])
        self.assertFalse(manager.grade("tase", [0.2, 0.1] * 15)["drift"])
        self.assertEqual(tase.eff_mult("2026-12-15", 1.5), 1.0)       # can't spend more than the account
        self.assertEqual(tase.eff_mult("2026-12-15", 0.5), 0.5)
        self.assertEqual(tase.eff_mult("2026-12-14", 1.5), 1.0)
        self.assertEqual(tase.eff_mult("2026-12-13", 1.5), 1.5)
