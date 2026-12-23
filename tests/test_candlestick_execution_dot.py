"""Draft execution planner and persistent lifecycle regression tests [DOT]."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from tradinglab.candlestick_engine.alpaca_executor import (
    AssetRules, Signal, QuoteSnapshot, PaperDryRunExecutor, PlanningError,
    plan_entry, entry_payload, request_model, assert_paper_client,
)
from tradinglab.candlestick_engine.state_manager import StateManager, StateError

T = datetime(2026, 12, 22, 16, 0, tzinfo=timezone.utc)
NOW = T + timedelta(seconds=1)
EQ = AssetRules("AAPL", "EQUITY", True, True, fractionable=True)
CRYPTO = AssetRules("BTC/USD", "CRYPTO", True, True,
                    min_order_size=D(".0001"), min_trade_increment=D(".0001"), price_increment=D(".1"))
S = Signal("eq-1", "AAPL", "EQUITY", "LONG", T, 60, D(100), D(98), D(2), True, True)
C = Signal("btc-1", "BTC/USD", "CRYPTO", "LONG", T, 60, D(100000), D(99000), D(500), True, True)
Q = QuoteSnapshot(D("100.03"), D("100.02"), D("100.04"), NOW, True)
CQ = QuoteSnapshot(D("100000"), D("99999.9"), D("100000.1"), NOW)
def equity():
    return plan_entry(S, EQ, 6000, 6000)
def crypto():
    return plan_entry(C, CRYPTO,6000,6000)
def intents(sm, role=None, kind=None):
    return [x for x in sm.pending_intents()
            if (role is None or x["order_id"].endswith(role)) and (kind is None or x["kind"] == kind)]
def stop_quote(sm, p, at=NOW):
    return sm.observe_stop(p.trade_id,bid=p.stop,ask=p.stop+D(".1"),quote_at=at,now=at)


def test_decimal_budget_and_whole_bracket():
    p=equity()
    assert p.trigger==D("100.02")
    assert p.stop==D("97.50")
    assert p.qty == p.qty.to_integral_value()
    assert p.mode=="PAPER_DRY_RUN"
    assert p.nominal_rr>=2 and p.modeled_risk<=D(60)
    o=entry_payload(p,Q,NOW)
    assert o["type"]=="limit" and o["order_class"]=="bracket"
    assert o["time_in_force"]=="day" and o["extended_hours"] is False
    assert o["stop_loss"]["stop_price"]=="97.50"
    assert p.entry_client_id==equity().entry_client_id
    assert p.from_dict(p.to_dict())==p


def test_fraction_and_crypto_routing():
    f=plan_entry(S,EQ,100,100,allow_fractional=True)
    assert 0<f.qty<1 and f.qty % D(".000000001")==0
    assert entry_payload(f,Q,NOW)["order_class"]=="simple"
    with pytest.raises(PlanningError): plan_entry(S,EQ,100,100)
    p=crypto()
    order=entry_payload(p,CQ,NOW)
    assert order["order_class"]=="simple" and order["type"]=="stop_limit"
    assert order["time_in_force"]=="gtc"
    assert p.qty % CRYPTO.min_trade_increment==0
    with pytest.raises(PlanningError): plan_entry(C,replace(CRYPTO,price_increment=None),6000,6000)
    with pytest.raises(PlanningError): plan_entry(replace(C,direction="SHORT"),CRYPTO,6000,6000)


def test_short_and_quote_gates():
    with pytest.raises(PlanningError): plan_entry(replace(S,direction="SHORT"),EQ,6000,6000)
    short_rules=replace(EQ,shortable=True,easy_to_borrow=True,observed_at=T)
    sh=plan_entry(replace(S,direction="SHORT"),short_rules,6000,6000,short_account_verified=True)
    assert sh.trigger<S.low and sh.target<sh.entry_limit<sh.stop
    with pytest.raises(PlanningError): plan_entry(replace(S,direction="SHORT"),replace(short_rules,observed_at=T-timedelta(minutes=6)),6000,6000,short_account_verified=True)
    for s in [replace(S,bar_closed=False), replace(S,confluence_passed=False), replace(S,bar_end=T+timedelta(seconds=1))]:
        with pytest.raises(PlanningError): plan_entry(s,EQ,6000,6000,now=T)
    p=equity()
    for q, now in [(replace(Q,regular_session=False),NOW),(replace(Q,last=D(100)),NOW),
                   (replace(Q,ask=D(101)),NOW),(Q,NOW+timedelta(minutes=1))]:
        with pytest.raises(PlanningError): entry_payload(p,q,now)


def test_cent_distance_subdollar_and_tick():
    p=plan_entry(replace(S,high=D(".901"),low=D(".9009"),atr=D(".0001")),EQ,6000,6000)
    q=QuoteSnapshot(p.trigger,p.trigger,p.trigger,NOW,True)
    assert p.trigger==D(".9012")
    with pytest.raises(PlanningError,match=r"\$0.01"): entry_payload(p,q,NOW)
    assert EQ.round_price(D(".99999"),up=True)==D(1)
    assert EQ.round_price(D("1.001"),up=False)==D(1)


def test_real_sdk_models_no_network(monkeypatch):
    pytest.importorskip("alpaca")
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import LimitOrderRequest, StopLimitOrderRequest
    paper=TradingClient("fake","fake",paper=True)
    monkeypatch.setattr(paper,"submit_order",lambda *_a,**_k: pytest.fail("submission forbidden"))
    exe=PaperDryRunExecutor(paper)
    p=exe.preview(equity(),Q,NOW)
    assert isinstance(p,LimitOrderRequest) and p.order_class.value=="bracket"
    f=exe.preview(plan_entry(S,EQ,100,100,allow_fractional=True),Q,NOW)
    assert isinstance(f,LimitOrderRequest) and f.qty<1 and f.order_class.value=="simple"
    c=exe.preview(crypto(),CQ,NOW)
    assert isinstance(c,StopLimitOrderRequest) and c.time_in_force.value=="gtc"
    with pytest.raises(PlanningError): PaperDryRunExecutor(TradingClient("fake","fake",paper=False))
    with pytest.raises(PlanningError): assert_paper_client(SimpleNamespace(_sandbox=True,_base_url="https://paper-api.alpaca.markets.evil.com"))
    with pytest.raises(PlanningError): assert_paper_client(SimpleNamespace(_sandbox=False,_base_url="https://paper-api.alpaca.markets"))


def test_ttl_idempotent_restart_and_cancel_ack(tmp_path):
    db=tmp_path/"state.sqlite"
    p=crypto()
    with StateManager(db) as sm:
        sm.register_plan(p,T)
        assert sm.queue_entry(p,CQ,NOW)==p.entry_client_id
        assert sm.queue_entry(p,CQ,NOW)==p.entry_client_id
        assert len(intents(sm,kind="SUBMIT"))==1
        assert sm.on_closed_bar(p.symbol,p.asset_class,60,T+timedelta(minutes=1))==[]
    with StateManager(db) as sm:
        assert sm.on_closed_bar(p.symbol,p.asset_class,60,T+timedelta(minutes=1))==[]
        assert sm.on_closed_bar(p.symbol,p.asset_class,60,T+timedelta(minutes=2))==[p.trade_id]
        assert len(intents(sm,kind="CANCEL"))==1
        assert len(intents(sm,kind="SUBMIT"))==0
        a=sm.on_order_update(p.entry_client_id,0,"canceled",T+timedelta(minutes=2),event_id="ack")
        assert a["status"]!="CANCELED"
        b=sm.on_order_update(p.entry_client_id,0,"canceled",T+timedelta(minutes=2),reconciled=True)
        assert b["status"]=="CANCELED"
        assert not sm.pending_intents()
        assert sm.queue_entry(p,CQ,NOW)==p.entry_client_id
        assert not sm.pending_intents()


def test_gap_and_conflicting_signal_fail_closed(tmp_path):
    p=crypto()
    with StateManager(tmp_path/"state") as sm:
        sm.register_plan(p,T)
        with pytest.raises(StateError):
            sm.register_plan(replace(p,signal_id="other"),T)
        assert sm.on_closed_bar(p.symbol,p.asset_class,60,T+timedelta(minutes=5))==[p.trade_id]
        with pytest.raises(StateError): sm.queue_entry(p,CQ,NOW)


def test_partial_entry_stop_waits_for_final_cancel_reconciliation(tmp_path):
    p=crypto(); db=tmp_path/"state"
    with StateManager(db) as sm:
        sm.queue_entry(p,CQ,NOW)
        sm.on_order_update(p.entry_client_id,D(".001"),"partial_fill",NOW,event_id="fill1")
        assert sm.snapshot(p.trade_id)["status"]=="ENTRY_PARTIAL_STOP_WATCH"
        assert not intents(sm,role="tp")
        assert stop_quote(sm,p)["status"]=="STOP_WAIT_CANCEL"
        assert len(intents(sm,role="entry",kind="CANCEL"))==1
        assert not intents(sm,role="stop")
        sm.on_order_update(p.entry_client_id,D(".001"),"canceled",NOW,event_id="cancel_ack")
    with StateManager(db) as sm:
        sm.on_order_update(p.entry_client_id,D(".002"),"partial_fill",NOW,event_id="late_fill")
        assert not intents(sm,role="stop")
        ack=sm.on_order_update(p.entry_client_id,D(".002"),"canceled",NOW,reconciled=True)
        assert ack["status"]=="STOP_EXIT_PENDING"
        stop=intents(sm,role="stop",kind="SUBMIT")
        assert len(stop)==1 and D(stop[0]["payload"]["qty"])==D(".002")
        assert stop[0]["payload"]["time_in_force"]=="ioc"
        stop_quote(sm,p,NOW+timedelta(seconds=1))
        assert len(intents(sm,role="stop"))==1
        sm.on_order_update(stop[0]["order_id"],D(".002"),"filled",NOW,event_id="stop")
        assert sm.snapshot(p.trade_id)["status"]=="CLOSED"


def test_tp_cancel_race_and_duplicate_fills(tmp_path):
    p=crypto(); db=tmp_path/"state"
    with StateManager(db) as sm:
        oid=sm.queue_entry(p,CQ,NOW)
        update={"execution_id":"one","order":{"client_order_id":oid,"filled_qty":str(p.qty),"status":"filled"}}
        sm.on_trade_update(update,NOW)
        sm.on_trade_update(update,NOW)
        tp=intents(sm,role="tp")[0]
        tid=tp["order_id"]
        sm.on_order_update(tid,D(".001"),"partial_fill",NOW,event_id="tp1")
        stop_quote(sm,p)
        assert len(intents(sm,role="tp",kind="CANCEL"))==1
        assert not intents(sm,role="stop")
        sm.on_order_update(tid,D(".001"),"canceled",NOW)
    with StateManager(db) as sm:
        sm.on_order_update(tid,D(".002"),"canceled",NOW,reconciled=True)
        st=intents(sm,role="stop")
        assert len(st)==1 and D(st[0]["payload"]["qty"])==p.qty-D(".002")
        sm.on_order_update(tid,D(".002"),"canceled",NOW,reconciled=True)
        assert len(intents(sm,role="stop"))==1
        sm.on_order_update(st[0]["order_id"],p.qty-D(".002"),"filled",NOW)
        assert sm.snapshot(p.trade_id)["status"]=="CLOSED"
        assert D(sm.snapshot(p.trade_id)["remaining_qty"])==0


def test_native_partial_and_no_duplicate_virtual_legs(tmp_path):
    p=equity()
    with StateManager(tmp_path/"state") as sm:
        oid=sm.queue_entry(p,Q,NOW)
        a=sm.on_order_update(oid,1,"partial_fill",NOW)
        assert a["status"]=="NATIVE_PARTIAL_UNPROTECTED"
        assert not intents(sm,role="tp")
        sm.on_order_update(oid,p.qty,"filled",NOW)
        assert sm.snapshot(p.trade_id)["status"]=="NATIVE_AWAITING_LEGS"
        sm.attach_native_leg(p.trade_id,"NATIVE_TP","broker-tp",p.qty,NOW)
        sm.attach_native_leg(p.trade_id,"NATIVE_STOP","broker-sl",p.qty,NOW)
        assert sm.snapshot(p.trade_id)["status"]=="NATIVE_BRACKET_TRACKING"
        sm.on_order_update("broker-tp",p.qty,"filled",NOW)
        assert sm.snapshot(p.trade_id)["status"]=="NATIVE_AWAITING_LEG_TERMINATION"
        sm.on_order_update("broker-sl",0,"canceled",NOW,reconciled=True)
        assert sm.snapshot(p.trade_id)["status"]=="CLOSED"
        assert not sm.pending_intents()


def test_conflicting_terminal_update_locks(tmp_path):
    p=crypto()
    with StateManager(tmp_path/"state") as sm:
        oid=sm.queue_entry(p,CQ,NOW)
        sm.on_order_update(oid,D(".002"),"canceled",NOW,reconciled=True)
        sm.on_order_update(oid,D(".003"),"partial_fill",NOW)
        assert sm.snapshot(p.trade_id)["status"]=="RECONCILE_REQUIRED"
        assert not intents(sm,kind="SUBMIT")


def test_model_rejects_unsupported_manual_payloads_and_expired_trigger():
    pytest.importorskip("alpaca")
    p=equity()
    o=entry_payload(p,Q,NOW)
    for invalid in [dict(o,symbol="BTC/USD"),dict(o,qty=".5"),dict(o,type="stop_limit"),
                    dict(o,extended_hours=True),dict(o,order_class="simple")]:
        with pytest.raises(PlanningError): request_model(invalid)
    late=T+timedelta(minutes=2)
    with pytest.raises(PlanningError,match="window elapsed"):
        entry_payload(p,replace(Q,timestamp=late),late)
