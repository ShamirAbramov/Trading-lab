from datetime import datetime,timedelta,timezone
from dataclasses import replace
from decimal import Decimal as D
import pytest
from tradinglab.candlestick_engine.risk_manager import ConfidenceInputs,grade_setup,Exposure,research_alpha_budget
from tradinglab.candlestick_engine.maker_order import MakerPolicy
from tradinglab.candlestick_engine.alpaca_executor import AssetRules,QuoteSnapshot,PlanningError,request_model
from tradinglab.candlestick_engine.risk_config import load_risk_config
T=datetime(2026,12,22,16,tzinfo=timezone.utc)
def inputs(rvol):
    return ConfidenceInputs(True,True,True,D(rvol),True,D("3.1"),D("1.5"),True,top15_contemporaneous_rank=15)
def test_tiers_and_explicit_missing_evidence():
    assert grade_setup(inputs("1.5")).tier=="B"
    assert grade_setup(inputs("2.199")).risk_fraction==D(".005")
    assert grade_setup(inputs("2.2")).risk_fraction==D(".01")
    for bad in (replace(inputs("1.49")),replace(inputs("2.2"),asset_4h_return_pct=D("3.0")),
                replace(inputs("2.2"),benchmark_4h_return_pct=None),
                replace(inputs("2.2"),rs_aligned_closed_window=False),
                replace(inputs("1.5"),mtf_aligned=False),
                replace(inputs("1.5"),top15_contemporaneous_rank=16),
                replace(inputs("2.2"),vwap_proximity_passed=False),replace(inputs("2.2"),closed_bar=False)):
        assert grade_setup(bad).tier is None
def test_alpha_research_separate_and_be_not_zero_risk():
    assert load_risk_config().risk_per_trade==D(".0075")
    g=grade_setup(inputs("2.2"))
    p=Exposure(D(15),D(100),D("101"),D(2),D(".2"))
    assert p.heat()==5
    b=research_alpha_budget(g,equity_usd=6000,positions=[p],outstanding_risk_usd=170,
                            portfolio_complete=True,daily_weekly_gate_passed=True,entry_count=1)
    assert b.allowed and b.risk_budget_usd==5 and b.modeled_heat_usd==175
    assert b.variant=="ALPHA_CONFIDENCE_RESEARCH"
    assert not research_alpha_budget(g,equity_usd=6000,positions=[replace(p,gap_stress_per_unit=D(0))],
                                     outstanding_risk_usd=0,portfolio_complete=True,daily_weekly_gate_passed=True,entry_count=1).allowed
    assert not research_alpha_budget(g,equity_usd=6000,positions=[p],outstanding_risk_usd=0,
                                     portfolio_complete=True,daily_weekly_gate_passed=False,entry_count=1).allowed
    b=research_alpha_budget(g,equity_usd=6000,positions=[],outstanding_risk_usd=0,
                            portfolio_complete=True,daily_weekly_gate_passed=True,entry_count=0)
    assert b.risk_budget_usd==60 and b.risk_fraction==D(".01")
R=AssetRules("BTC/USD","CRYPTO",True,True,min_order_size=D(".001"),min_trade_increment=D(".001"),
             price_increment=D(".1"))
Q=QuoteSnapshot(D("100000"),D("99999.9"),D("100000.1"),T)
def maker():
    return MakerPolicy.preview("signal",R,"buy",".01",Q,T,confirmed_entry=True)
def test_maker_limit_price_and_no_guarantee():
    m=maker()
    assert m.price==Q.bid and m.expires_at==T+timedelta(seconds=30)
    assert m.payload["type"]=="limit" and m.payload["time_in_force"]=="gtc"
    assert "post_only" not in m.payload and m.maker_confirmed is False
    assert MakerPolicy.preview("s",R,"sell",".01",Q,T,verified_reducing_qty=".01").price==Q.ask
    for bad in (replace(Q,timestamp=T-timedelta(seconds=31)),replace(Q,bid=Q.ask),replace(Q,bid=D("99999.99"))):
        with pytest.raises(PlanningError): MakerPolicy.preview("s",R,"buy",".01",bad,T,confirmed_entry=True)
    with pytest.raises(PlanningError): MakerPolicy.preview("s",R,"sell",".01",Q,T)
def test_cancel_confirmation_partial_fill_and_no_double_replacement():
    m=maker()
    assert MakerPolicy.cancel_due(m,T+timedelta(seconds=29))==m
    canceled=MakerPolicy.cancel_due(m,T+timedelta(seconds=30))
    assert canceled.status=="CANCEL_REQUESTED"
    stale=Q
    now=T+timedelta(seconds=31)
    fresh=replace(Q,timestamp=now)
    with pytest.raises(PlanningError): MakerPolicy.replacement(canceled,R,fresh,now,confirmed_entry=True)
    ack=MakerPolicy.reconcile(canceled,status="CANCELED",cumulative_filled=".003")
    with pytest.raises(PlanningError): MakerPolicy.replacement(ack,R,fresh,now,confirmed_entry=True)
    late=MakerPolicy.reconcile(ack,status="PARTIAL",cumulative_filled=".004")
    assert late.status=="CANCEL_UNRECONCILED"
    final=MakerPolicy.reconcile(late,status="CANCELED",cumulative_filled=".004",authoritative_terminal=True)
    nxt=MakerPolicy.replacement(final,R,fresh,now,confirmed_entry=True)
    assert nxt.quantity==D(".006") and nxt.generation==1
    assert nxt.client_order_id!=m.client_order_id
    assert nxt==MakerPolicy.replacement(final,R,fresh,now,confirmed_entry=True)
    with pytest.raises(PlanningError): MakerPolicy.reconcile(final,status="CANCELED",cumulative_filled=".005",authoritative_terminal=True)
def test_actual_sdk_preview_is_simple_limit_model():
    pytest.importorskip("alpaca")
    obj=request_model(maker().payload)
    assert obj.order_class.value=="simple" and obj.time_in_force.value=="gtc" and obj.qty==.01
