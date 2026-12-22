from dataclasses import replace
from datetime import datetime, timedelta, timezone
import subprocess
import sys
from unittest.mock import Mock
import json
from zoneinfo import ZoneInfo

import pytest

from tradinglab import tase_event_radar as app
from tradinglab.event_radar.tase_opening import IndexMembers, OpeningSnapshot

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
    assert len(events) == 1
    event = events[0]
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
    snapshots=[OpeningSnapshot("1", "AAA.TA", 104, 100, NOW.replace(minute=0),
                              NOW, 200_000, 100_000, 10, prior, verified_price_basis=True)]
    p=app.scan_tase_opening_payload(now=NOW, verified_trading_session=NOW.date(), memberships=groups, snapshots=snapshots)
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
    assert d["official_index_counts"]=={"TA-125":124,"TA-SME60":60}
