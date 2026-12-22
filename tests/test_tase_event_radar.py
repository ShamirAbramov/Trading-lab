from dataclasses import replace
from datetime import datetime, timedelta, timezone
import subprocess
import sys
from unittest.mock import Mock
import json
from zoneinfo import ZoneInfo

import pytest

from tradinglab import tase_event_radar as app
from tradinglab.event_radar.tase_opening import EquityRoster, IndexMembers, OpeningSnapshot

IL = ZoneInfo("Asia/Jerusalem")
NOW = datetime(2026, 12, 21, 10, 5, 15, tzinfo=IL)
# The field names below are test-fixture keys; they do not attest the private Maya schema.
FIELDS = dict(report_id="RptCode", title="Subject", published_at="PubDate",
              category="Category", source_url="OfficialUrl", company_name="CompanyName", security_id="SecurityNo")
EXAMPLE = dict(RptCode="r1", Subject="הסכם לאספקת מוצרים", PubDate="2026-12-21T09:54:00+02:00",
               Category="material_contract", OfficialUrl="https://maya.tase.co.il/reports/details/1001",
               CompanyName="מיטרוניקס בע״מ")


def test_mock_maya_material_and_technical_reports():
    _, issuers = app.load_universe()
    source = Mock(return_value={"Reports": [
        EXAMPLE, {**EXAMPLE, "RptCode": "r2", "Subject": "זימון אסיפה", "Category": "meeting"},
        {**EXAMPLE, "RptCode": "r3", "PubDate": ""}, {**EXAMPLE, "RptCode": "r4", "SecurityNo": "9999"},
    ]})
    events = app.scan_maya_payload(source, detection_time=NOW, issuers=issuers,
                                   field_map=FIELDS, envelope="Reports",
                                   category_map={"material_contract": "contract"})
    source.assert_called_once_with()
    assert len(events) == 2
    event = events[0]
    assert events[1]["symbol"] == "UNMAPPED.TA"
    assert events[1]["company_name"] == EXAMPLE["CompanyName"]
    assert events[1]["source_url"] == EXAMPLE["OfficialUrl"]
    assert event["symbol"] == "MTRN.TA"
    assert event["status"] == "WATCH_ONLY"
    assert event["is_simulated_fill"] is False
    assert event["event_time_ist"] == "2026-12-21T09:54:00+02:00"
    assert event["detection_time_ist"] == "2026-12-21T10:05:15+02:00"
    assert event["event_time"].endswith("+00:00")
    assert not {"order","side","shares","fill_price"} & set(event)


def test_ambiguous_names_and_invalid_payload_fail_closed():
    _, issuers = app.load_universe()
    duplicate = replace(next(x for x in issuers if x.security_id == '1091065'), security_id="2222", yahoo_symbol="XYZ.TA")
    assert app.resolve_issuer((*issuers, duplicate), company_name=' מיטרוניקס  בע"מ ') is None
    assert app.resolve_issuer((*issuers, duplicate), security_id="01091065").yahoo_symbol == "MTRN.TA"
    assert app.resolve_issuer(issuers, security_id="999", company_name="מיטרוניקס") is None
    with pytest.raises(ValueError, match="envelope"):
        app.scan_maya_payload(Mock(return_value={"error": "access denied"}), detection_time=NOW,
                              issuers=issuers, field_map=FIELDS, envelope="Reports")


def test_fixture_opening_gap_wire_observation():
    prior = NOW-timedelta(days=1)
    groups=[IndexMembers("TA-125", NOW.date(), prior, frozenset({"1"})),
            IndexMembers("TA-SME60", NOW.date(), prior, frozenset({"2"}))]
    roster=EquityRoster(NOW.date(), prior, frozenset({"1","2"}), 2, True)
    snapshots=[OpeningSnapshot("1", "AAA.TA", 104, 100, NOW.replace(minute=0),
                              NOW, 300_000, 100_000, 10, prior, verified_price_basis=True)]
    p=app.scan_tase_opening_payload(now=NOW, verified_trading_session=NOW.date(), memberships=groups, roster=roster, snapshots=snapshots)
    assert (p["state"], p["expected"], p["evaluable"]) == ("partial",2,1)
    assert p["rejected"] == {"missing_snapshot":1}
    w=p["watches"][0]
    assert (w["gap_pct"], w["status"], w["is_simulated_fill"]) == (4.0,"WATCH_ONLY",False)
    assert w["event_time_ist"] != w["detection_time_ist"]


def test_fixture_cli_does_not_claim_complete_source():
    p=subprocess.run([sys.executable, "-m", "tradinglab.tase_event_radar"], capture_output=True, text=True, check=True)
    d=json.loads(p.stdout)
    assert d["mode_has_no_live_ingestion"]
    assert d["mode"]=="WATCH_ONLY"
    assert not d["complete"]
    assert d["membership_complete"]
    assert not d["all_equities_verified"]
    assert d["full_exchange_roster_source_status"] == "unavailable"
    assert d["official_index_counts"]=={"TA-125":124,"TA-SME60":60}


def _event(*, name=EXAMPLE["CompanyName"], sid=None, report="r5", when=NOW):
    _, issuers = app.load_universe()
    src = {**EXAMPLE, "RptCode": report, "CompanyName": name, "SecurityNo": sid}
    return app.scan_maya_payload(lambda: {"Reports": [src]}, detection_time=when, issuers=issuers,
                                field_map=FIELDS, envelope="Reports", category_map={"material_contract": "contract"})[0]


def _quote(now=NOW, turnover=250_000, price=12.5, **kw):
    return dict(quote_time=now.isoformat(), turnover_ils=turnover, price=price,
                session_open=True, **kw)


def test_off_index_opening_active_at_absolute_liquidity_floor():
    _, issuers = app.load_universe()
    prior = NOW-timedelta(days=1)
    roster = EquityRoster(NOW.date(), prior, frozenset({"1091065"}), 1, True)
    row = OpeningSnapshot("1091065","MTRN.TA",119,100,NOW.replace(minute=0),
                          NOW,300000,100000,10,prior,verified_price_basis=True)
    op = app.scan_tase_opening_payload(now=NOW, verified_trading_session=NOW.date(), roster=roster, snapshots=[row])
    batch = app.build_tase_snapshot(maya_watches=[],opening_payload=op,
            quotes_by_symbol={"MTRN.TA":_quote()},as_of=NOW,issuers=issuers)
    assert len(batch["active_watch"]) == 1
    a = batch["active_watch"][0]
    assert a["symbol"] == "MTRN.TA" and a["metrics"]["opening_gap_from_prev_close_pct"] == 19
    assert a["status"] == "WATCH_ONLY" and a["eligibility"]["is_simulated_fill"] is False
    from tradinglab.radar_aggregator import aggregate
    public = aggregate(now=NOW,tase=batch)
    assert public["active_watch"][0]["symbol"] == "MTRN.TA" and not public["trading_enabled"]


def test_unmapped_material_report_stays_blocked_even_with_placeholder_quote():
    e = _event(name='חברה חדשה בע"מ',sid="9999999")
    assert e["status"] == "WATCH_ONLY" and e["symbol"] == "UNMAPPED.TA"
    batch = app.build_tase_snapshot(maya_watches=[e],opening_payload=None,
        quotes_by_symbol={"UNMAPPED.TA":_quote(turnover=999999)},as_of=NOW)
    assert not batch["active_watch"]
    row = batch["blocked_watch"][0]
    assert row["company_name"] == 'חברה חדשה בע"מ' and row["source_url"] == EXAMPLE["OfficialUrl"]
    assert row["quote_time"] is None and row["eligibility"]["reject_reason"] == "UNKNOWN_SYMBOL_MAPPING"
    from tradinglab.radar_aggregator import aggregate
    p = aggregate(now=NOW,tase=batch)
    assert p["blocked_watch"][0]["eligibility"]["reject_reason"] == "UNKNOWN_SYMBOL_MAPPING"
    assert not p["trading_enabled"]


@pytest.mark.parametrize("quote,reason",[
    (_quote(turnover=249999),"LOW_TURNOVER_ILS"),
    (_quote(turnover=0),"LOW_TURNOVER_ILS"),
    (_quote(turnover=None),"MISSING_DATA"),
    (_quote(price=0),"MISSING_DATA"),
    (_quote(now=NOW-timedelta(minutes=6)),"STALE_DATA"),
    (_quote(now=NOW+timedelta(seconds=1)),"STALE_DATA"),
    ({**_quote(), "session_open":False},"PRE_OPEN_PENDING_LIQUIDITY"),
    ({**_quote(), "session_open":None},"MISSING_SESSION_STATE"),
])
def test_liquidity_blocks_are_visible(quote,reason):
    e=_event()
    batch = app.build_tase_snapshot(maya_watches=[e],opening_payload=None,
            quotes_by_symbol={"MTRN.TA":quote},as_of=NOW)
    assert not batch["active_watch"]
    assert batch["blocked_watch"][0]["eligibility"]["reject_reason"] == reason


def test_preopen_without_quote_and_new_quote_promotes_same_report():
    from tradinglab.radar_aggregator import aggregate
    pre = NOW.replace(hour=9,minute=59)
    event = _event(when=pre)
    first = app.build_tase_snapshot(maya_watches=[event],opening_payload=None,quotes_by_symbol={},as_of=pre)
    p = aggregate(now=pre,tase=first)
    assert p["blocked_watch"][0]["eligibility"]["reject_reason"]=="PRE_OPEN_PENDING_LIQUIDITY"
    fresh = app.build_tase_snapshot(maya_watches=[event],opening_payload=None,
                                   quotes_by_symbol={"MTRN.TA":_quote()},as_of=NOW)
    q = aggregate(now=NOW,tase=fresh,previous=p)
    assert len(q["active_watch"])==1 and not q["blocked_watch"]
    assert q["active_watch"][0]["detection_time"] == p["blocked_watch"][0]["detection_time"]


def test_normalization_quote_variants_and_distinct_unmapped_report_companies():
    assert app.normalize_company_name('  א״ב   בע"מ ') == app.normalize_company_name("א'ב")
    a = _event(name="חברה א",sid="9991",report="same")
    b = _event(name="חברה ב",sid="9992",report="same")
    batch = app.build_tase_snapshot(maya_watches=[a,b],opening_payload=None,quotes_by_symbol={},as_of=NOW)
    assert len({x["alert_id"] for x in batch["blocked_watch"]}) == 2


def test_full_roster_loader_rejects_historical_indices_and_missing_count(tmp_path):
    with pytest.raises(ValueError, match="full-equity"):
        app.load_equity_roster(app.DEFAULT_UNIVERSE)
    d=json.loads(app.DEFAULT_UNIVERSE.read_text())
    d["equity_roster"]={"all_equities_verified":True,"effective_session":str(NOW.date()),
                        "available_at":(NOW-timedelta(days=1)).isoformat(),"security_ids":["1091065"],"official_count":2}
    p=tmp_path/"roster.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match="count"):
        app.load_equity_roster(p)
    d["equity_roster"]["official_count"]=1
    p.write_text(json.dumps(d))
    roster,_=app.load_equity_roster(p)
    assert roster.security_ids==frozenset({"1091065"})
