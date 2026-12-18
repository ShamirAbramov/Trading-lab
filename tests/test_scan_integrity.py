"""Offline regression: real scanner/run boundaries and research worker."""
from contextlib import redirect_stdout
from datetime import date, datetime, time as clock_time, timedelta, timezone
import io
import json
import os
import subprocess
from threading import Barrier
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import time

import _path  # noqa
import numpy as np

with patch.dict(os.environ, {"SL_NO_PIP": "1"}):
    from experiments import strategylab_run
from tradinglab.__main__ import main
from tradinglab.cloud import Cloud, publish_if_alerted
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar, Series
from tradinglab.core.io import read_json, write_json
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import AlpacaProvider, AlphaVantageProvider, StooqProvider, YahooProvider
from tradinglab.strategylab.data import from_dataframe, from_minutes
from tradinglab.strategylab.features import build
from tradinglab.watchdog import assess
from test_cloud import StandIn, offline_http


class ScannerIntegrity(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = cal.session(date(2025, 10, 1))[0] + timedelta(hours=1)
        self.provider = StandIn()
        self.cloud = Cloud(self.temp.name, now=self.now, provider=self.provider, http=offline_http())
        self.cloud.ws.config["universe_day"] = ["AAA"]
        self.cloud.ws.config["watchlist"] = []
        self.scan_file = str(Path(self.temp.name, "scans", "latest_day.json"))
        self.old = {"created": "2025-09-30T20:00:00Z", "opportunities": []}
        write_json(self.scan_file, self.old)
        self.bar = Bar(self.now - timedelta(minutes=5), 100, 101, 99, 100, 1000)

    def test_stale_or_future_bars_do_not_publish(self):
        for move in (-125, 5):
            b = Bar(self.bar.time + timedelta(minutes=move), 100, 101, 99, 100, 1000)
            with patch.object(self.provider, "intraday", return_value=Series("AAA", "5m", [b], "fixture")):
                self.assertEqual(self.cloud.scan("day"), 0)
                self.assertEqual(self.cloud.last_scan_status, "empty")
                self.assertEqual(read_json(self.scan_file), self.old)

    def test_fresh_checkpoint_survives_downstream_failure(self):
        with patch.object(self.provider, "intraday", return_value=Series("AAA", "5m", [self.bar], "fixture")), \
             patch.object(self.cloud, "_snapshot", side_effect=RuntimeError("optional stage failed")):
            self.cloud.scan("day")
        doc = read_json(self.scan_file)
        self.assertEqual(doc["market_as_of"], self.bar.time.isoformat())
        self.assertEqual(doc["coverage"]["fresh"], 1)
        self.assertEqual(doc["scan_status"], "complete")
        self.assertEqual(doc["enrichment_status"], "partial")
        self.assertIn("charts", doc["enrichment_incomplete"])

    def test_cli_open_session_then_stale_fallback_recovers(self):
        # Real argparse -> cmd_cloud -> Cloud.run -> paper book, scanner and on-disk checks.
        # The only external dependency is replaced with deterministic provider fixtures.
        end_date = self.now.astimezone(cal.ET).date()
        orig_intraday = self.provider.intraday
        calls = []
        def fixture(symbol, interval="5m", days=30, end=None):
            s = orig_intraday(symbol, interval, days, end=end or end_date)
            # Pin fixture's request date to a known exchange session.
            calls.append(symbol)
            return s
        self.cloud.ws.config["fx"]["source"] = "fixed"
        def run_cli():
            out = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), patch("tradinglab.cloud.Cloud", return_value=self.cloud), \
                 redirect_stdout(out):
                main(["cloud", "run", "--mode", "day", "--home", self.temp.name])
            return json.loads(out.getvalue().strip().splitlines()[-1])

        saved = self.provider.daily("AAA", end_date - timedelta(days=420), end_date)
        def wrong_history(*args, **kwargs):
            return Series("AAA", "1d", saved.bars[:-10], "stale fixture")
        with patch.object(self.provider, "intraday", side_effect=fixture):
            first = run_cli()
            self.assertEqual(first["scan_status"], "complete")
            self.assertTrue(first["market_as_of"])
            self.assertTrue(Path(self.temp.name, "paper", "day", "status.json").exists())
            scan_before = read_json(self.scan_file)
            with patch.object(self.provider, "daily", side_effect=wrong_history):
                bad = run_cli()
            self.assertEqual(bad["scan_status"], "empty")
            self.assertEqual(read_json(self.scan_file), scan_before)
            health = str(Path(self.temp.name, "health.json"))
            self.assertEqual(read_json(health)["day"]["consecutive_empty_scans"], 1)
            recover = run_cli()
            self.assertEqual(recover["scan_status"], "complete")
            self.assertEqual(read_json(health)["day"]["consecutive_empty_scans"], 0)
        self.assertTrue(calls)

    def test_delayed_data_does_not_replace_newer_publication(self):
        newer = self.bar.time.isoformat()
        old = {"market_as_of": newer, "created": "original", "opportunities": []}
        write_json(self.scan_file, old)
        lagged = {"market_as_of": (self.bar.time - timedelta(minutes=5)).isoformat(), "created": "new"}
        self.assertFalse(self.cloud._save_day_checkpoint(lagged))
        self.assertEqual(read_json(self.scan_file), old)
        self.assertTrue(self.cloud._save_day_checkpoint({"market_as_of": newer, "created": "new"}))
        self.assertEqual(read_json(self.scan_file)["created"], "original")

    def test_equal_watermark_partial_cannot_replace_better_result(self):
        mark = self.bar.time.isoformat()
        good = dict(market_as_of=mark, created="original", scanned=50, scan_status="complete",
                    coverage={"daily": 50})
        write_json(self.scan_file, good)
        bad = dict(market_as_of=mark, created="new", scan_status="partial", coverage={"daily": 4})
        self.assertFalse(self.cloud._save_day_checkpoint(bad))
        self.assertEqual(read_json(self.scan_file), good)

    def test_real_provider_calendar_conventions_pass_daily_gate(self):
        # Fixture strings/epochs have the actual parser shapes. Include the NY DST change,
        # Thanksgiving closure and the following early-close session; no real network or keys.
        last = date(2025, 11, 28)
        today = cal.next_trading_day(last)
        self.cloud.now = cal.session(today)[0] + timedelta(hours=1)
        intr = Bar(self.cloud.now - timedelta(minutes=5), 100, 101, 99, 100, 100000)
        s_intr = Series("AAA", "5m", [intr], "fixture")
        days = list(cal.trading_days(last - timedelta(days=56), last))
        csv_body = "\n".join(f"{d},100,101,99,100,100000" for d in days)
        n = len(days)
        yahoo = {"chart": {"result": [{"timestamp": [int(cal.session(d)[0].timestamp()) for d in days],
                   "meta": {"exchangeTimezoneName": "America/New_York"}, "indicators": {"quote": [{
                     "open":[100]*n,"high":[101]*n,"low":[99]*n,"close":[100]*n,"volume":[100000]*n}]}}]}}
        class AlpacaFixture:
            def bars(self, *args, **kwargs):
                return {"AAA": [Bar(datetime.combine(d, clock_time(0), cal.ET).astimezone(timezone.utc),
                                    100, 101, 99, 100, 100000) for d in days]}
        series = [YahooProvider.parse("AAA", yahoo, "1d"),
                  StooqProvider.parse("AAA", "Date,Open,High,Low,Close,Volume\n" + csv_body),
                  AlphaVantageProvider.parse("AAA", "timestamp,open,high,low,close,volume\n" + csv_body, "1d"),
                  AlpacaProvider(data=AlpacaFixture()).daily("AAA", days[0], last)]
        for item in series:
            self.assertEqual([cal.to_et(b.time).date() for b in item.bars], days, item.source)
            with patch.object(self.provider, "daily", return_value=item), \
                 patch.object(self.provider, "intraday", return_value=s_intr):
                self.cloud.scan("day")
            self.assertEqual(self.cloud.last_scan_status, "complete", item.source)
        dropped = Series("AAA", "1d", series[0].bars[:-5] + series[0].bars[-4:], "gapped fixture")
        with patch.object(self.provider, "daily", return_value=dropped), \
             patch.object(self.provider, "intraday", return_value=s_intr):
            self.cloud.scan("day")
        self.assertEqual(self.cloud.last_scan_status, "empty")

    def test_core_survives_zero_optional_budget(self):
        s = Series("AAA", "5m", [self.bar], "fixture")
        with patch.object(self.provider, "intraday", return_value=s), patch("tradinglab.cloud.DAY_ENRICH_SEC", 0), \
             patch.object(self.cloud, "_snapshot") as snapshot:
            self.cloud.scan("day")
        snapshot.assert_not_called()
        result = read_json(self.scan_file)
        self.assertEqual(result["scan_status"], "complete")
        self.assertEqual(result["enrichment_status"], "partial")
        self.assertIn("charts", result["enrichment_incomplete"])

    def test_snapshot_cannot_relabel_stale_bars_as_today(self):
        y = Bar(self.bar.time - timedelta(days=1), 12, 12, 12, 12, 10)
        for pairs in [
            (("AAA", [y]), ("BBB", [self.bar])),
            (("BBB", [self.bar]), ("AAA", [y])),
        ]:
            self.cloud._snapshot({}, {sym: Series(sym, "5m", bars, "fixture") for sym, bars in pairs})
            chart = read_json(str(Path(self.temp.name, "market", "intraday.json")))
            self.assertEqual(chart["day"], "2025-10-01")
            self.assertEqual(set(chart["bars"]), {"BBB"})

    def test_partial_does_not_advance_health(self):
        state = str(Path(self.temp.name, "health.json"))
        write_json(state, {"day": {"last_ok": "previous"}})
        with patch.object(self.cloud, "_run", return_value={"scan_status": "partial", "session": "open"}):
            self.cloud.run("day")
        self.assertEqual(read_json(state)["day"]["last_ok"], "previous")
        self.assertEqual(read_json(state)["day"]["scan_status"], "partial")

    def test_watchdog_checks_published_scan_even_with_fresh_health(self):
        site = {"overview": {"built": self.now.isoformat(), "health": {
               "day": {"last_ok": self.now.isoformat()}, "swing": {"last_ok": self.now.isoformat()}}},
                "scan_day": self.old, "market_live": {"updated": self.now.isoformat()}}
        codes = {x["code"] for x in assess(self.now, [{"status": "in_progress"}], site)}
        self.assertIn("day_publication_stale", codes)
        self.assertNotIn("day_scan_stale", codes)

    def test_timed_out_alert_publish_retries_without_consuming_watermark(self):
        alerts = Path(self.temp.name, "alerts.log")
        alerts.write_text("one\ntwo\n")
        state = str(Path(self.temp.name, "market", "alerts_published.json"))
        write_json(state, {"n": 1, "t": 0})
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_TOKEN": "offline-test"}, clear=True), \
             patch("subprocess.run", side_effect=subprocess.TimeoutExpired("timeout", 32)) as run:
            self.assertFalse(publish_if_alerted(self.temp.name, min_gap=0))
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][:3], ["timeout", "--kill-after=3", "25s"])
            self.assertEqual(read_json(state)["n"], 1)
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_TOKEN": "offline-test"}, clear=True), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess("timeout", 0)):
            self.assertTrue(publish_if_alerted(self.temp.name, min_gap=0))
        self.assertEqual(read_json(state)["n"], 2)

    def test_parallel_cache_requests_have_distinct_staging_files(self):
        rendezvous = Barrier(2)
        def capture(*args):
            rendezvous.wait(timeout=3)
            return b"response"
        http = HttpClient(transport=capture, cache_dir=str(Path(self.temp.name, "http")))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: http.get("https://example.invalid", ttl=60), range(2)))
        self.assertEqual(results, [b"response"] * 2)
        self.assertEqual(len(list(Path(http.cache_dir).iterdir())), 1)
        self.assertEqual(http.get("https://example.invalid", ttl=60), b"response")

    def test_transport_budget_caps_request_and_refuses_new_io(self):
        used = []
        def capture(url, headers, body, timeout):
            used.append(timeout)
            return b"sample"
        http = HttpClient(transport=capture)
        with http.with_deadline(time.monotonic() + 2):
            self.assertEqual(http.get("https://example.invalid/"), b"sample")
            with http.with_deadline(time.monotonic() - 1):
                with self.assertRaisesRegex(HttpError, "scan deadline"):
                    http.get("https://example.invalid/")
        self.assertEqual(len(used), 1)
        self.assertLessEqual(used[0], 2)


class ResistanceIntegrity(TestCase):
    def fixture(self, omitted=None, minute_only=False, shorter=False, zero_volume=False):
        days = list(cal.trading_days(date(2023, 1, 3), date(2023, 6, 27)))
        if shorter:
            days.pop(0)  # 119 valid prior sessions is not equivalent to 120 expected with one missing
        d, m = [], []
        for day in days:
            close_min = 13 * 60 if day in cal.early_closes(day.year) else 16 * 60
            for mi in range(570, close_min):
                if day == omitted and (not minute_only or mi == 720):
                    continue
                d.append(day)
                m.append(mi)
        d = np.array(d, dtype="datetime64[D]")
        m = np.array(m)
        c = np.full(len(d), 100.0)
        h = np.where((d == np.datetime64("2023-03-30")) & (m == 720), 102., c)
        h = np.where((d == d[-1]) & (m == 580), 103., h)
        l = np.where((d == d[-1]) & (m == 585), 97., 99.9)
        return from_minutes("AAA", m, d, c, h, l, c, np.full(len(d), 0 if zero_volume else 10000), adjust=False)

    def test_worker_rejects_whole_or_partial_missing_session(self):
        good = self.fixture()
        missing = date(2023, 3, 30)
        cases = [good, self.fixture(missing), self.fixture(missing, minute_only=True), self.fixture(shorter=True)]
        self.assertEqual([len(s.dates) for s in cases], [121, 120, 121, 120])
        self.assertEqual([bool(build(s)["resist_ok"][-1]) for s in cases], [True, False, False, True])
        for s, ok in zip(cases, [True, False, False, True]):
            with patch.object(strategylab_run, "load", return_value=s), \
                 patch.dict(strategylab_run.G, SPY=good, QQQ=good), \
                 patch.object(strategylab_run, "a_signals", return_value=[(s.n-1, 4, 98., "test")]):
                trades = strategylab_run.worker("AAA")["trades"]
            i = np.flatnonzero(trades["sid"] == -1)[0]
            self.assertEqual(bool(np.isfinite(trades["ret_resist"][i])), ok)
            self.assertEqual(trades["xm_resist"][i] == -1, not ok)

    def test_missing_first_prints_disables_the_opening_window(self):
        tt = np.array([575, 576, 577])
        d = np.full(len(tt), np.datetime64("2023-05-01"), dtype="datetime64[D]")
        c = np.full(len(tt), 100.0)
        sd = from_minutes("AAA", tt, d, c, c, c, c, c, adjust=False)
        f = build(sd)
        self.assertFalse(f["opening_ok"][0])
        self.assertTrue(np.isnan(f["gap"][0]))
        self.assertTrue(np.isnan(f["ret_open"]).all())

    def test_early_close_excludes_extended_minutes_without_counting_as_missing(self):
        tt = np.tile(np.arange(570, 960), 2)
        ds = [np.datetime64("2023-11-24"), np.datetime64("2023-11-27")]
        dd = np.repeat(ds, 390)
        c = np.full(len(tt), 100.0)
        h = np.where((tt >= 780) & (dd == ds[0]), 900., c)
        sd = from_minutes("AAA", tt, dd, c, h, c, c, c, adjust=False)
        self.assertAlmostEqual(sd.quality[0], 210 / 390)
        f = build(sd)
        self.assertTrue(f["resist_ok"][1])
        self.assertEqual(f["pdh"][1], 100.0)

    def test_zero_volume_has_no_infinite_relative_volume(self):
        f = build(self.fixture(zero_volume=True))
        self.assertFalse(np.isinf(f["rvol_cum"]).any())
        self.assertFalse(np.isinf(f["rvol_bar"]).any())


class ResearchInputIntegrity(TestCase):
    def setUp(self):
        import pandas as pd
        self.pd = pd
        self.df = pd.DataFrame(dict(ts=pd.date_range("2023-03-13 13:30Z", periods=390, freq="min"),
                                    open=100., high=100.1, low=99.9, close=100., volume=100))

    def test_rejects_timestamp_volume_and_bool_cells(self):
        frame = self.df
        for unit in ("ms", "ns"):
            bad = frame.assign(volume=frame.ts.dt.tz_localize(None).to_numpy(dtype=f"datetime64[{unit}]"))
            with self.assertRaisesRegex(ValueError, "volume must contain numeric"):
                from_dataframe("AAA", bad)
        bad = frame.copy()
        bad["low"] = bad["low"].astype(object)
        bad.loc[120, "low"] = True
        with self.assertRaisesRegex(ValueError, "low must contain numeric"):
            from_dataframe("AAA", bad)

    def test_missing_volume_does_not_count_as_observed(self):
        for dtype in ("float64", "Int64", "object", "string"):
            bad = self.df.copy()
            bad["volume"] = bad["volume"].astype(dtype)
            bad.loc[120, "volume"] = self.pd.NA
            sd = from_dataframe("AAA", bad)
            self.assertAlmostEqual(sd.quality[0], 389 / 390)
            self.assertEqual(sd.V.sum(), 38900)

    def test_subnano_and_opaque_integer_timestamps(self):
        pd = self.pd
        bad = self.df.iloc[:3].copy()
        bad["ts"] = ["2023-03-13T13:30:00Z", "2023-03-13T13:30:00.0000000009Z", "2023-03-13T13:31:00Z"]
        self.assertAlmostEqual(from_dataframe("AAA", bad).quality[0], 2 / 390)
        bad["ts"] = pd.Series([1678714200000000000] * 3, dtype=object)
        with self.assertRaisesRegex(ValueError, "ts must be timestamps"):
            from_dataframe("AAA", bad)
