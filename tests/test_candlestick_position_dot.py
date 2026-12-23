"""Active exit research policy and durable, guarded preview [DOT]."""
from datetime import datetime,timedelta,timezone
from decimal import Decimal as D
from dataclasses import replace
import pytest

from tradinglab.candlestick_engine.position_manager import PositionManager as PM, PositionBar
from tradinglab.candlestick_engine.state_manager import StateManager, StateError
from tradinglab.candlestick_engine.alpaca_executor import AssetRules, Signal, QuoteSnapshot, plan_entry

T=datetime(2026,12,22,16,tzinfo=timezone.utc)

def bar(m,o,h,l,c,atr="1",session_close=None):
    return PositionBar(T+timedelta(minutes=m),D(o),D(h),D(l),D(c),D(atr),session_close)

def start(qty=10,direction="LONG"):
    return PM.start(direction,100,98 if direction=="LONG" else 102,qty,1,1,".01",T)


def test_breakeven_scale_then_monotonic_runner_hard_target():
    p=start()
    a=PM.evaluate(p,bar(1,100,102.2,99,102))
    assert a.action=="HOLD" and a.position.stop==D("100.10")
    b=PM.evaluate(a.position,bar(2,102,108,101,107))
    assert b.action=="SCALE_OUT" and b.quantity==D(5)
    assert b.price_level==D(103)
    assert PM.evaluate(b.position,bar(3,107,108,106,107)).action=="HOLD"
    p=PM.confirm_scale(b.position,5)
    d=PM.evaluate(p,bar(3,107,108,106,107))
    assert d.action=="HARD_TARGET" and d.quantity==5 and d.price_level==107
    p=PM.confirm_scale(b.position,5)
    x=PM.evaluate(p,bar(3,104,106,103,105))
    assert x.position.stop==D("106.50")  # prior observed high watermark 108
    y=PM.evaluate(x.position,bar(4,107,107,106.75,106.8,atr="5"))
    assert y.position.stop>=x.position.stop


def test_stop_first_same_bar_and_short_symmetry():
    a=PM.evaluate(start(),bar(1,97,108,96,104))
    assert a.action=="STOP" and a.price_level==97 and a.quantity==10
    p=start(direction="SHORT")
    b=PM.evaluate(p,bar(1,100,101,92,93))
    assert b.action=="SCALE_OUT" and b.quantity==5 and b.position.stop==D("99.90")
    assert PM.evaluate(b.position,bar(1,100,101,92,93)).position==b.position


def test_odd_indivisible_and_fractional_precision():
    p=start(1)
    a=PM.evaluate(p,bar(1,100,104,99,103))
    assert a.action=="HOLD" and a.position.scale_reconciled
    assert PM.evaluate(a.position,bar(2,104,107,102,106)).quantity==1
    p=PM.start("LONG",100,98,".75",".25",".25",".01",T)
    a=PM.evaluate(p,bar(1,100,104,99,103))
    assert a.action=="SCALE_OUT" and a.quantity==D(".25")
    assert PM.confirm_scale(a.position,".25").remaining==D(".50")
    with pytest.raises(ValueError): PM.confirm_scale(a.position,".50")


def fixture():
    rules=AssetRules("AAPL","EQUITY",True,True)
    s=Signal("active-a","AAPL","EQUITY","LONG",T,60,D(100),D(98),D(2),True,True)
    p=plan_entry(s,rules,6000,6000)
    q=QuoteSnapshot(D("100.03"),D("100.02"),D("100.04"),T+timedelta(seconds=1),True)
    return p,q


def test_active_native_conflict_and_weighted_fill(tmp_path):
    p,q=fixture()
    db=tmp_path/"state"
    with StateManager(db) as sm:
        with pytest.raises(StateError): sm.register_active_plan(p,T,price_increment=".01")
        p=replace(p,entry_mode="LOCAL_TRIGGER_VIRTUAL_OCO")
        sm.register_active_plan(p,T,price_increment=".01")
        oid=sm.queue_entry(p,q,q.timestamp)
        sm.on_order_update(oid,p.qty,"filled",q.timestamp)
        assert sm.snapshot(p.trade_id)["status"]=="ACTIVE_WAIT_FILL_AVG"
        sm.on_order_update(oid,p.qty,"filled",q.timestamp,filled_avg_price="100.05")
        snap=sm.snapshot(p.trade_id)
        assert snap["active_position"]["state"]["entry_price"]=="100.05"
        assert snap["active_position"]["state"]["initial_stop"]==str(p.stop)
        assert all(not i["order_id"].endswith("tp") for i in sm.pending_intents())
    with StateManager(db) as sm:
        snap=sm.snapshot(p.trade_id)
        assert snap["status"]=="ACTIVE_POSITION_OPEN"
        assert snap["active_position"]["revision"]==0
        x=sm.observe_position_bar(p.trade_id,bar(2,100.5,"105",100,104,session_close=T+timedelta(hours=3)))
        assert x["status"]=="ACTIVE_SCALE_PENDING"
        scale=x["orders"]["SCALE"]
        assert D(scale["qty"])==p.qty//2
        sm.on_order_update(scale["id"],1,"partial_fill",T+timedelta(minutes=2))
        # Next quote below active BE triggers cancel; never overlap a final sell.
        sm.observe_stop(p.trade_id,bid=99,ask="99.01",quote_at=T+timedelta(minutes=3),now=T+timedelta(minutes=3))
        assert sm.snapshot(p.trade_id)["status"]=="ACTIVE_EXIT_WAIT_SCALE_CANCEL"
        sm.on_order_update(scale["id"],1,"canceled",T+timedelta(minutes=3))
        assert "STOP" not in sm.snapshot(p.trade_id)["orders"]
    with StateManager(db) as sm:
        sm.on_order_update(scale["id"],2,"canceled",T+timedelta(minutes=4),reconciled=True)
        x=sm.snapshot(p.trade_id)
        assert x["status"]=="ACTIVE_FINAL_EXIT_PENDING"
        assert D(x["orders"]["STOP"]["qty"])==p.qty-2
        assert x["active_position"]["state"]["scale_reconciled"] is True
        assert len([i for i in sm.pending_intents() if i["order_id"].endswith("stop")])==1


def test_early_close_flattens_no_market_order_until_reconciled(tmp_path):
    p,q=fixture();p=replace(p,entry_mode="LOCAL_TRIGGER_VIRTUAL_OCO")
    with StateManager(tmp_path/"state") as sm:
        sm.register_active_plan(p,T,price_increment=".01")
        oid=sm.queue_entry(p,q,q.timestamp)
        sm.on_order_update(oid,1,"partial_fill",q.timestamp,filled_avg_price="100.04")
        sm.observe_position_bar(p.trade_id,bar(2,100,101,99,100,session_close=T+timedelta(minutes=7)))
        assert "STOP" not in sm.snapshot(p.trade_id)["orders"]
        sm.on_order_update(oid,1,"canceled",T+timedelta(minutes=2),reconciled=True)
        x=sm.snapshot(p.trade_id)
        assert x["active_position"]["exit_reason"]=="EOD"
        assert D(x["orders"]["STOP"]["qty"])==1


def test_baseline_policy_not_retroactively_changed(tmp_path):
    p,q=fixture();p=replace(p,entry_mode="LOCAL_TRIGGER_VIRTUAL_OCO")
    with StateManager(tmp_path/"state") as sm:
        sm.register_plan(p,T)
        with pytest.raises(StateError):
            sm.register_active_plan(p,T,price_increment=".01")


def test_unfilled_armed_cutoff_and_forming_bar(tmp_path):
    p,q=fixture();p=replace(p,entry_mode="LOCAL_TRIGGER_VIRTUAL_OCO")
    with StateManager(tmp_path/"state") as sm:
        sm.register_active_plan(p,T,price_increment=".01")
        closed=bar(1,100,101,99,100,session_close=T+timedelta(minutes=6))
        with pytest.raises(StateError): sm.observe_position_bar(p.trade_id,replace(closed,closed=False))
        assert sm.observe_position_bar(p.trade_id,closed)["status"]=="CANCELED"
        with pytest.raises(StateError): sm.queue_entry(p,q,q.timestamp)
