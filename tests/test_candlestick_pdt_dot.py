"""Paper-only buying-power and legacy PDT guard tests [DOT]."""
from datetime import datetime,date,timedelta,timezone
from dataclasses import replace
from decimal import Decimal as D
from types import SimpleNamespace
import pytest
from tradinglab.candlestick_engine.pdt_guard import AccountSnapshot, BrokerRegime, PDTGuard,read_paper_account
from tradinglab.candlestick_engine.alpaca_executor import PlanningError

T=datetime(2026,12,22,16,tzinfo=timezone.utc)
DAYS=[date(2026,12,i) for i in (16,17,18,21,22)]
DATA=dict(id="paper-fixture",status="ACTIVE",crypto_status="ACTIVE",currency="USD",cash="6000",
          equity="6000",buying_power="12000",non_marginable_buying_power="3500",
          effective_buying_power="10000",account_blocked=False,trading_blocked=False,
          trade_suspended_by_user=False)

def snapshot(**changes):
    return AccountSnapshot.from_sdk(dict(DATA,**changes),T,regime=BrokerRegime.ALPACA_INTRADAY_MARGIN,regime_confirmed_at=T)

def reserve(g,s,key,notional=1000,**kw):
    return g.reserve_entry(s,key=key,asset_class=kw.pop("asset_class","EQUITY"),direction=kw.pop("direction","LONG"),
                           now=kw.pop("now",T),notional=notional,**kw)

def legacy(count=2):
    return replace(snapshot(daytrade_count=count,pattern_day_trader=False),regime=BrokerRegime.LEGACY_CONFIRMED)

def test_cash_only_no_leverage_no_crypto_shift(tmp_path):
    g=PDTGuard(tmp_path/"db")
    s=snapshot()
    assert s.legacy_count is None and s.legacy_pdt is None
    assert reserve(g,s,"a",6001).reason=="INSUFFICIENT_CASH_BUYING_POWER"
    assert reserve(g,s,"a",3000).allowed
    assert reserve(g,s,"a",3000).allowed
    c=reserve(g,s,"crypto",600,asset_class="CRYPTO")
    assert not c.allowed and c.cash_cap==500
    assert reserve(g,s,"short",100,direction="SHORT").reason=="UNLEVERAGED_LONG_ONLY"
    assert reserve(g,replace(s,regime=BrokerRegime.UNKNOWN),"u").reason=="REGIME_UNKNOWN"
    assert reserve(g,snapshot(buying_power=None),"m").reason=="BUYING_POWER_UNKNOWN"
    assert reserve(g,snapshot(crypto_status="INACTIVE"),"x",asset_class="CRYPTO").reason=="CRYPTO_NOT_ENABLED"
    g.close()


def test_blocked_stale_and_unknown_flags_never_block_protective_exit(tmp_path):
    g=PDTGuard(tmp_path/"db")
    assert reserve(g,snapshot(), "stale",now=T+timedelta(seconds=31)).reason=="STALE_ACCOUNT_SNAPSHOT"
    assert reserve(g,snapshot(trading_blocked=True),"blocked").reason=="ACCOUNT_BLOCKED_OR_FLAG_UNKNOWN"
    assert reserve(g,snapshot(trading_blocked=None),"unknown").reason=="ACCOUNT_BLOCKED_OR_FLAG_UNKNOWN"
    assert reserve(g,snapshot(cash="NaN"),"nan").reason=="BUYING_POWER_UNKNOWN"
    assert reserve(g,snapshot(),"risk",fee_buffer="-1").reason=="INVALID_ACCOUNT_OR_NOTIONAL"
    assert g.protective_exit().allowed
    g.close()


def test_legacy_slots_reserve_until_count_reconciliation(tmp_path):
    path=tmp_path/"db"
    g=PDTGuard(path); s=legacy()
    kw=dict(session=DAYS[-1],last_five_sessions=DAYS)
    assert reserve(g,s,"a",**kw).allowed
    assert reserve(g,s,"b",**kw).reason=="LEGACY_DAY_TRADE_BUDGET_EXHAUSTED"
    g.reconcile(s.account_id,"a",filled=True)
    g.reconcile(s.account_id,"a",broker_snapshot_includes_fill=True)
    g.close()
    g=PDTGuard(path)
    assert reserve(g,s,"b",**kw).reason=="LEGACY_DAY_TRADE_BUDGET_EXHAUSTED"
    g.reconcile_legacy_slot(s.account_id,"a",broker_count_includes_roundtrip=True)
    assert reserve(g,legacy(3),"b",**kw).reason=="LEGACY_DAY_TRADE_BUDGET_EXHAUSTED"
    assert reserve(g,legacy(1),"b",**kw).allowed
    assert reserve(g,replace(s,legacy_count=None),"c",**kw).reason=="LEGACY_PDT_FIELDS_UNAVAILABLE"
    assert reserve(g,s,"c").reason=="LEGACY_EXCHANGE_SESSION_CALENDAR_REQUIRED"
    g.close()


def test_cancel_final_releases_cash_but_contradiction_rejected(tmp_path):
    g=PDTGuard(tmp_path/"db");s=snapshot()
    assert reserve(g,s,"a",6000).allowed
    assert not reserve(g,s,"b").allowed
    with pytest.raises(ValueError): g.reconcile(s.account_id,"a")
    g.reconcile(s.account_id,"a",terminal_no_fill=True)
    assert reserve(g,s,"b").allowed
    with pytest.raises(ValueError): g.reconcile(s.account_id,"a",filled=True)
    g.close()


def test_sdk_read_only_guard():
    pytest.importorskip("alpaca")
    from alpaca.trading.client import TradingClient
    c=TradingClient("dummy","dummy",paper=True)
    calls=[]
    c.get_account=lambda: calls.append("get_account") or DATA
    c.submit_order=lambda *a,**k: pytest.fail("order submit forbidden")
    p=read_paper_account(c,now=lambda:T,regime=BrokerRegime.ALPACA_INTRADAY_MARGIN,regime_confirmed_at=T)
    assert calls==["get_account"] and p.buying_power==12000
    with pytest.raises(PlanningError): read_paper_account(TradingClient("dummy","dummy",paper=False),now=lambda:T)


def test_preview_entry_uses_existing_quote_and_candidate_guards(tmp_path):
    from tradinglab.candlestick_engine.alpaca_executor import Signal,AssetRules,QuoteSnapshot,plan_entry
    g=PDTGuard(tmp_path/"db")
    p=plan_entry(Signal("fixture","AAPL","EQUITY","LONG",T,60,D(100),D(98),D(2),True,True),
                 AssetRules("AAPL","EQUITY",True,True),6000,6000)
    now=T+timedelta(seconds=1)
    q=QuoteSnapshot(D("100.03"),D("100.02"),D("100.04"),now,True)
    with pytest.raises(PlanningError): g.preview_entry(snapshot(),p,replace(q,regular_session=False),now=now)
    assert not g.db.execute("SELECT 1 FROM pdt_reservations").fetchone()
    denied,payload=g.preview_entry(snapshot(effective_buying_power="NaN"),p,q,now=now)
    assert not denied.allowed and payload is None
    passed,payload=g.preview_entry(snapshot(),p,q,now=now)
    assert passed.allowed and payload["client_order_id"]==p.entry_client_id
    g.close()
