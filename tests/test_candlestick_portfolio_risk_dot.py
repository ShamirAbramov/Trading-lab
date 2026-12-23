from dataclasses import replace
from decimal import Decimal as D
from datetime import datetime,timedelta,timezone
import json
import pytest
from tradinglab.candlestick_engine.risk_config import load_risk_config,ConfigError
from tradinglab.candlestick_engine.portfolio_risk import PortfolioSnapshot,PortfolioRiskGuard,period_keys
from tradinglab.candlestick_engine.pdt_guard import AccountSnapshot,BrokerRegime
from tradinglab.candlestick_engine.alpaca_executor import Signal,AssetRules,plan_entry
T=datetime(2026,12,22,16,tzinfo=timezone.utc)
def account(now=T):
    return AccountSnapshot.from_sdk(dict(id="a",status="ACTIVE",crypto_status="ACTIVE",currency="USD",
        cash="6000",equity="6000",buying_power="24000",effective_buying_power="12000",
        non_marginable_buying_power="3000",account_blocked=False,trading_blocked=False,trade_suspended_by_user=False),
        now,regime=BrokerRegime.ALPACA_INTRADAY_MARGIN,regime_confirmed_at=now)
def portfolio(now=T,**kw):
    p=PortfolioSnapshot("a",now,D(6000),D(6000),D(6000),*period_keys(now),D(0),D(0),D(0),0,True,True)
    return replace(p,**kw)
def test_config_and_unsafe_rejection(tmp_path):
    c=load_risk_config()
    assert c.initial_capital==6000 and c.risk_per_trade==D(".0075")
    assert c.daily_kill_switch==D("-.02") and c.weekly_kill_switch==D("-.045")
    assert c.timeframe_seconds("EQUITY")==900 and c.timeframe_seconds("CRYPTO")==3600
    bad=tmp_path/"bad.yaml";bad.write_text('{"mode":"PAPER_DRY_RUN","mode":"LIVE"}')
    with pytest.raises(ConfigError): load_risk_config(bad)
    with pytest.raises(ConfigError): PortfolioRiskGuard(tmp_path/"db",replace(c,risk_per_trade=D(".1")))
def test_sizing_and_heat_no_leverage(tmp_path):
    g=PortfolioRiskGuard(tmp_path/"db")
    b=g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY")
    assert b.allowed and b.max_risk_usd==45 and b.risk_fraction==D(".0075") and b.buying_power==6000
    b=g.sizing_budget(portfolio(open_risk_usd=D(170)),account(),now=T,asset_class="EQUITY")
    assert b.max_risk_usd==10
    assert g.sizing_budget(portfolio(open_risk_usd=D(180)),account(),now=T,asset_class="EQUITY").reason=="PORTFOLIO_HEAT_EXHAUSTED"
    assert g.sizing_budget(portfolio(),account(),now=T,asset_class="CRYPTO").buying_power==3000
    assert not g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY",direction="SHORT").allowed
    g.close()
def test_persistent_daily_weekly_kill_switch_and_flows(tmp_path):
    db=tmp_path/"db";g=PortfolioRiskGuard(db)
    assert g.sizing_budget(portfolio(current_equity=D(5880)),account(),now=T,asset_class="EQUITY").reason=="KILL_SWITCH_LATCHED"
    g.close();g=PortfolioRiskGuard(db)
    assert not g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY").allowed
    tomorrow=T+timedelta(days=1)
    assert g.sizing_budget(portfolio(tomorrow),account(tomorrow),now=tomorrow,asset_class="EQUITY").allowed
    w=portfolio(tomorrow,current_equity=D(5700),day_open_equity=D(5700))
    assert g.sizing_budget(w,account(tomorrow),now=tomorrow,asset_class="EQUITY").reason=="KILL_SWITCH_LATCHED"
    thursday=T+timedelta(days=2)
    assert not g.sizing_budget(portfolio(thursday),account(thursday),now=thursday,asset_class="EQUITY").allowed
    monday=T+timedelta(days=6)
    assert g.sizing_budget(portfolio(monday),account(monday),now=monday,asset_class="EQUITY").allowed
    flow=portfolio(monday,current_equity=D(6500),day_net_external_flows=D(700),week_net_external_flows=D(700))
    assert not g.sizing_budget(flow,account(monday),now=monday,asset_class="EQUITY").allowed
    assert g.protective_exit().allowed
    g.close()
def test_missing_stale_account_marks_and_new_york_midnight(tmp_path):
    g=PortfolioRiskGuard(tmp_path/"db")
    assert not g.sizing_budget(portfolio(coverage_complete=False),account(),now=T,asset_class="EQUITY").allowed
    assert not g.sizing_budget(portfolio(),account(),now=T+timedelta(seconds=31),asset_class="CRYPTO").allowed
    assert not g.sizing_budget(portfolio(),replace(account(),buying_power=None),now=T,asset_class="EQUITY").allowed
    assert not g.sizing_budget(portfolio(),replace(account(),trading_blocked=None),now=T,asset_class="EQUITY").allowed
    # UTC Tuesday but still Monday ET, one portfolio timezone shared by crypto.
    dt=datetime(2026,12,22,2,tzinfo=timezone.utc)
    assert period_keys(dt)==("2026-12-21","2026-12-21")
    assert g.sizing_budget(portfolio(entries_today=2),account(),now=T,asset_class="EQUITY").reason=="DAILY_ENTRIES_EXHAUSTED"
    g.close()
def test_reservation_before_and_after_size(tmp_path):
    g=PortfolioRiskGuard(tmp_path/"db")
    def create(symbol):
        budget=g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY")
        return plan_entry(Signal(symbol,symbol,"EQUITY","LONG",T,900,D(100),D(98),D(2),True,True),
            AssetRules(symbol,"EQUITY",True,True),budget.account_equity,budget.buying_power,risk_fraction=budget.risk_fraction)
    a=create("AAPL");assert g.reserve_plan(portfolio(),account(),a,now=T).allowed
    assert g.reserve_plan(portfolio(),account(),a,now=T).allowed
    b=create("MSFT");assert g.reserve_plan(portfolio(),account(),b,now=T).allowed
    assert g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY").reason=="DAILY_ENTRIES_EXHAUSTED"
    g.reconcile("a",a.entry_client_id,state="VOID")
    assert g.sizing_budget(portfolio(),account(),now=T,asset_class="EQUITY").allowed
    assert g.reserve_plan(portfolio(),account(),replace(a,timeframe_seconds=60),now=T).reason=="PRIMARY_TIMEFRAME_MISMATCH"
    assert g.reserve_plan(portfolio(),account(),replace(a,modeled_risk=D(100)),now=T).reason=="PLAN_RISK_INCONSISTENT"
    g.close()
