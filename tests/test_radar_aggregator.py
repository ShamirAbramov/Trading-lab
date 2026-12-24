from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from tradinglab.radar_aggregator import aggregate

NOW = datetime(2026, 12, 21, 17, 15, tzinfo=timezone.utc)


def item(aid="j1", *, market="US", delay=0, passed=True, reason=None, spread=.2):
    t = NOW-timedelta(minutes=delay)
    return dict(alert_id=aid, status="WATCH_ONLY" if passed else "WATCH_ONLY_BLOCKED", market=market,
                symbol="FIXTURE", company_name="Fixture company", headline="fixture only",
                trigger_type="ALPACA_NEWS" if market=="US" else "MAYA_REPORT",
                event_time=(t-timedelta(seconds=10)).isoformat(),
                quote_time=(t-timedelta(seconds=5)).isoformat(), detection_time=t.isoformat(),
                metrics={"spread_pct":spread,"dollar_or_ils_volume":750_000,"last_price":4.0},
                eligibility=dict(liquidity_passed=passed,reject_reason=reason,is_simulated_fill=False))


def batch(*xs):
    return dict(active_watch=[x for x in xs if x["status"]=="WATCH_ONLY"],
                blocked_watch=[x for x in xs if x["status"]=="WATCH_ONLY_BLOCKED"])


class RadarAggregatorTest(unittest.TestCase):
    def test_dedupe_each_id_across_runs_latest_and_sort(self):
        old=aggregate(now=NOW,us=batch(item("same",delay=5),item("other",delay=6),item("gone",delay=1440)))
        merged=aggregate(now=NOW+timedelta(seconds=1),us=batch(item("same"),item("same",delay=2)),previous=old)
        self.assertEqual([x["alert_id"] for x in merged["active_watch"]],["same"])
        self.assertEqual(merged["blocked_watch"][0]["alert_id"], "other")
        self.assertEqual(merged["blocked_watch"][0]["eligibility"]["reject_reason"], "STALE_DATA")
        self.assertEqual(merged["generated_at_ist"],"2026-12-21T19:15:01+02:00")

    def test_us_watch_expires_when_quote_stale_and_can_revalidate(self):
        old=aggregate(now=NOW,us=batch(item()))
        later=NOW+timedelta(minutes=6)
        d=aggregate(now=later,previous=old)
        row,=d["blocked_watch"]
        self.assertEqual(row["eligibility"]["reject_reason"], "STALE_DATA")
        self.assertEqual(d["active_watch"], [])
        fresh=item()
        fresh["quote_time"]=later.isoformat()
        fresh["eligibility_time"]=later.isoformat()
        d=aggregate(now=later,us=batch(fresh),previous=d)
        self.assertEqual(d["active_watch"][0]["detection_time"], fresh["detection_time"].replace("+00:00","Z"))
        self.assertIs(d["active_watch"][0]["is_simulated_fill"], False)

    def test_quote_after_eligibility_does_not_promote(self):
        fresh=item(delay=1)
        fresh["quote_time"]=NOW.isoformat()
        d=aggregate(now=NOW,us=batch(fresh))
        self.assertEqual(d["active_watch"], [])
        self.assertEqual(d["blocked_watch"][0]["eligibility"]["reject_reason"], "STALE_DATA")

    def test_blocked_newer_routes_to_visible_history(self):
        previous=aggregate(now=NOW,us=batch(item(delay=20)))
        d=aggregate(now=NOW,us=batch(item(passed=False,reason="WIDE_SPREAD")),previous=previous)
        self.assertEqual(d["active_watch"],[])
        self.assertEqual(d["blocked_watch"][0]["eligibility"]["reject_reason"],"WIDE_SPREAD")
        self.assertEqual(d["coverage_summary"]["us"]["blocked_watch_count"],1)

    def test_does_not_emit_trading_or_simulated_fill_even_for_bad_input(self):
        x=item()
        x.update(status="BUY",trading_enabled=True,is_simulated_fill=True,order={"shares":100})
        x["eligibility"]["is_simulated_fill"]=True
        d=aggregate(now=NOW,us=batch(x) | {"blocked_watch":[x]})
        self.assertIs(d["trading_enabled"],False)
        self.assertEqual(d["active_watch"],[])
        row=d["blocked_watch"][0]
        self.assertEqual(row["status"],"WATCH_ONLY_BLOCKED")
        self.assertEqual(row["eligibility"]["reject_reason"],"INVALID_SAFETY_STATE")
        self.assertIs(row["is_simulated_fill"],False)
        self.assertIs(row["eligibility"]["is_simulated_fill"],False)
        self.assertNotIn("order",row)

    def test_quote_not_inferred_and_no_data_not_empty_success(self):
        x=item()
        del x["quote_time"]
        x["snapshot_time"]=NOW.isoformat()
        d=aggregate(now=NOW,us=batch(x))
        q=d["blocked_watch"][0]
        self.assertIsNone(q["quote_time"])
        self.assertEqual(q["eligibility"]["reject_reason"],"MISSING_DATA")
        self.assertEqual(d["coverage_summary"]["tase"]["source_status"],"unavailable")
        self.assertIsNone(d["coverage_summary"]["tase"]["scanned_ok"])

    def test_us_exact_thresholds_and_optional_source_url_sanitized(self):
        x=item("wide",spread=.5)
        y=item("thin")
        y["metrics"]["dollar_or_ils_volume"]=500_000
        z=item("safe",spread=.49)
        z["source_url"]="https://www.sec.gov/Archives/example?session=private#fragment"
        d=aggregate(now=NOW,us=batch(x,y,z))
        self.assertEqual({e["eligibility"]["reject_reason"] for e in d["blocked_watch"]},
                         {"WIDE_SPREAD","LOW_DOLLAR_VOLUME"})
        self.assertEqual(d["active_watch"][0]["source_url"],"https://www.sec.gov/Archives/example")

    def test_tase_independent_gate_missing_price_turnover_and_stale(self):
        a=item("thin",market="TASE")
        a["metrics"]["dollar_or_ils_volume"]=249999
        b=item("noknown",market="TASE")
        b["symbol"]="UNMAPPED.TA"
        c=item("noprice",market="TASE")
        c["metrics"]["last_price"]=0
        e=item("stale",market="TASE",delay=7)
        f=item("valid",market="TASE")
        f["metrics"]["dollar_or_ils_volume"]=250000
        d=aggregate(now=NOW,tase=batch(a,b,c,e,f))
        self.assertEqual([x["alert_id"] for x in d["active_watch"]],["valid"])
        self.assertEqual({x["eligibility"]["reject_reason"] for x in d["blocked_watch"]},
                         {"UNKNOWN_SYMBOL_MAPPING","LOW_TURNOVER_ILS","MISSING_DATA","STALE_DATA"})

    def test_unrepresentable_price_blocks_instead_of_crashing(self):
        x = item()
        x["metrics"]["last_price"] = 10 ** 400
        d = aggregate(now=NOW, us=batch(x))
        self.assertEqual(d["active_watch"], [])
        self.assertEqual(d["blocked_watch"][0]["eligibility"]["reject_reason"], "MISSING_DATA")

    def test_optional_radar_failure_does_not_stop_dashboard(self):
        from unittest.mock import patch
        from tradinglab.cloud import build_site
        with TemporaryDirectory() as td:
            out = Path(td) / "site"
            with patch("tradinglab.radar_aggregator.aggregate", side_effect=ValueError("bad feed")):
                build_site(str(Path(td) / "lab"), str(out))
            self.assertTrue((out / "index.html").exists())
            self.assertFalse((out / "data" / "live_radar.json").exists())

    def test_exporter_reads_only_public_approved_data_and_publishes_actual_path(self):
        from tradinglab.cloud import build_site
        now=datetime.now(timezone.utc)
        x=item(market="TASE")
        x.update(event_time=(now-timedelta(minutes=2)).isoformat(),
                 quote_time=(now-timedelta(seconds=30)).isoformat(),
                 detection_time=(now-timedelta(seconds=15)).isoformat())
        with TemporaryDirectory() as td:
            h=Path(td)/"lab"
            p=h/"market"
            p.mkdir(parents=True)
            out=Path(td)/"site"
            f=p/"event_radar_tase.json"
            f.write_text(json.dumps(batch(x) | {"visibility":"private"}))
            build_site(str(h),str(out))
            dest=out/"data"/"live_radar.json"
            self.assertEqual(json.loads(dest.read_text())["active_watch"],[])
            f.write_text(json.dumps(batch(x) | {"visibility":"public_approved"}))
            build_site(str(h),str(out))
            d=json.loads(dest.read_text())
            self.assertEqual(d["active_watch"][0]["alert_id"],x["alert_id"])
            self.assertFalse(d["trading_enabled"])

    def test_roundtrip_real_scanner_adapters_and_private_default(self):
        from tradinglab.radar_aggregator import write_batch
        from tradinglab.tase_event_radar import build_tase_snapshot
        from tradinglab.us_event_radar import normalize_news, build_us_snapshot
        published, detected = NOW-timedelta(minutes=2), NOW-timedelta(seconds=20)
        news = normalize_news("ALPACA", {"news": [{"id": 12, "headline": "Example contract",
            "created_at": published.isoformat(), "symbols": ["FICT"]}]}, detection_time=detected)
        # A market snapshot can legitimately arrive after the news was first detected.
        quotes = {"FICT": {"quote_time": NOW.isoformat(), "price": 10, "bid": 9.99, "ask": 10,
                           "dollar_volume": 800_000}}
        us = build_us_snapshot(news, quotes, as_of=NOW, coverage={
            "source_status": "verified", "news_checked": 1, "sec_filings_checked": 0})
        open_payload = {"state": "partial", "expected": 1, "evaluable": 0,
                        "rejected": {"missing_snapshot": 1}, "watches": [],
                        "detection_time": detected.isoformat(), "blocked": [("9", "TEST.TA", "missing_snapshot")]}
        tase = build_tase_snapshot(maya_watches=[{"event_id":"a1", "symbol": "TEST.TA",
             "event_time": published.isoformat(), "detection_time": detected.isoformat(),
             "snapshot_time": NOW.isoformat(), "title": "Example disclosure"}],
             opening_payload=open_payload, quotes_by_symbol={}, as_of=NOW)
        merged = aggregate(now=NOW, tase=tase, us=us)
        self.assertEqual([x["symbol"] for x in merged["active_watch"]], ["FICT"])
        self.assertEqual(merged["active_watch"][0]["trigger_type"], "ALPACA_NEWS")
        self.assertEqual(merged["active_watch"][0]["quote_time"], "2026-12-21T17:15:00Z")
        self.assertEqual(len(merged["blocked_watch"]), 2)
        self.assertTrue(all(x["quote_time"] is None and x["eligibility"]["reject_reason"] == "MISSING_DATA"
                            for x in merged["blocked_watch"]))
        with TemporaryDirectory() as tmp:
            dest = write_batch(tmp, market="US", batch=us | {"visibility":"public_approved"})
            self.assertEqual(json.loads(dest.read_text())["visibility"], "private")
            write_batch(tmp, market="US", batch=us, distribution_approved=True)
            self.assertEqual(json.loads(dest.read_text())["visibility"], "public_approved")
