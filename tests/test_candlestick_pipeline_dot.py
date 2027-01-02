"""End-to-end synthetic data->closed pattern->plan->SQLite lifecycle [DOT]."""
from decimal import Decimal as D
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tradinglab.candlestick_engine.data_client import ClosedBarBuffer
from tradinglab.candlestick_engine.engine import analyze_closed_bars, plan_research_signal, register_research_plan
from tradinglab.candlestick_engine.alpaca_executor import AssetRules, QuoteSnapshot, PlanningError, request_model
from tradinglab.candlestick_engine.state_manager import StateManager


def hammer():
    n=180;t=pd.date_range('2026-12-20',periods=n,freq='5min',tz='UTC');c=100.3+.13*np.sin(np.arange(n)*1.7)
    o=c+.025*np.cos(np.arange(n));h=np.maximum(o,c)+.14;l=np.minimum(o,c)-.14;v=np.full(n,100.)
    c[-4:-1]=[100.3,100.18,100.05];o[-4:-1]=c[-4:-1]+.02;h[-4:-1]=o[-4:-1]+.10;l[-4:-1]=c[-4:-1]-.13
    l[-20]=99.72;o[-1]=100.;c[-1]=100.04;h[-1]=100.05;l[-1]=99.68;v[-1]=200
    return pd.DataFrame(dict(open=o,high=h,low=l,close=c,volume=v),index=t)


def test_full_stream_to_persisted_deduplicated_preview(tmp_path):
    raw=hammer();b=ClosedBarBuffer('BTC/USD','CRYPTO','5m',revision_grace_seconds=0)
    for t,row in raw.iterrows():
        for k in range(5):
            st=t+pd.Timedelta(minutes=k)
            raw_min=dict(S='BTC/USD',t=st,o=row.open if k==0 else row.close,h=row.high,l=row.low,c=row.close,v=row.volume/5)
            b.ingest(raw_min,st+pd.Timedelta(minutes=1))
    now=raw.index[-1]+pd.Timedelta('5m')
    f=b.advance(now)['BTC/USD']
    pd.testing.assert_frame_equal(f.reset_index(drop=True),raw.reset_index(drop=True),check_dtype=False)
    assert b.advance(now)['BTC/USD'].empty
    rows=analyze_closed_bars(f,asset_class='CRYPTO',symbol='BTC/USD',timeframe='5m',as_of=now)
    row=rows.iloc[-1]
    assert row.status=='CONFIRMED_RESEARCH' and row.bullish_hammer and row.feed!='LOCAL_UNVERIFIED'
    rules=AssetRules('BTC/USD','CRYPTO',True,True,min_order_size=D('.001'),min_trade_increment=D('.001'),price_increment=D('.01'))
    plan=plan_research_signal(row,rules,account_equity=6000,buying_power=6000,as_of=now)
    assert plan.mode=='PAPER_DRY_RUN' and plan.nominal_rr>=2
    assert plan.signal_id==row.signal_id
    with StateManager(tmp_path/'fixture.sqlite') as state:
        assert register_research_plan(state,plan,as_of=now)==plan.trade_id
        assert not state.pending_intents()
        assert register_research_plan(state,plan,as_of=now)==plan.trade_id
        q=QuoteSnapshot(D('100.04'),D('100.03'),D('100.05'),now.to_pydatetime())
        oid=state.queue_entry(plan,q,now.to_pydatetime())
        assert state.queue_entry(plan,q,now.to_pydatetime())==oid
        assert len(state.pending_intents())==1
        payload=state.pending_intents()[0]['payload']
        # The SDK validates the inert request if installed; never calls submit_order.
        if pytest.importorskip('alpaca'):
            assert request_model(payload) is not None
    with StateManager(tmp_path/'fixture.sqlite') as state:
        assert len(state.pending_intents())==1
        assert not state.on_closed_bar('BTC/USD','CRYPTO',300,(now+pd.Timedelta('5m')).to_pydatetime())
        assert state.on_closed_bar('BTC/USD','CRYPTO',300,(now+pd.Timedelta('10m')).to_pydatetime())==[plan.trade_id]
    broken=row.copy();broken['volume_pass']=float('nan')
    with pytest.raises(PlanningError):plan_research_signal(broken,rules,account_equity=6000,buying_power=6000,as_of=now)


def test_offline_cli_json(tmp_path):
    f=hammer();f.index.name='timestamp';src=tmp_path/'bars.csv';f.to_csv(src);out=tmp_path/'out.json';now=f.index[-1]+pd.Timedelta('5m')
    subprocess.run([sys.executable,'-m','tradinglab.candlestick_engine','--bars',str(src),'--symbol','BTC/USD','--asset-class','CRYPTO','--timeframe','5m','--as-of',now.isoformat(),'--out',str(out)],check=True)
    d=json.loads(out.read_text());assert d['trading_enabled'] is False and d['is_simulated_fill'] is False
    assert d['status_counts']['CONFIRMED_RESEARCH']>=1
    assert any(x['status']=='CONFIRMED_RESEARCH' and x['feed']=='LOCAL_UNVERIFIED' for x in d['signals'])


def test_paper_probe_never_submits_or_reads_live_account():
    from types import SimpleNamespace as NS
    from tradinglab.candlestick_engine.paper_smoke import probe
    class Client:
        _sandbox=True;_base_url='https://paper-api.alpaca.markets'
        def get_account(self):return NS(status='ACTIVE',trading_blocked=False,id='DO_NOT_EXPORT',buying_power='DO_NOT_EXPORT')
        def get_asset(self,symbol):return NS(asset_class='us_equity' if '/' not in symbol else 'crypto',tradable=True,fractionable=True)
        def submit_order(self,*a,**k):raise AssertionError('submission forbidden')
    class Reader:
        def historical(self,symbol,*a,**kw):
            f=pd.DataFrame({'close':[1.]});f.attrs.update(missing_buckets=0,market_scope='TEST');return {symbol:f}
    now=pd.Timestamp('2026-12-22T15:30Z').to_pydatetime()
    d=probe(Client(),now,lambda feed:Reader())
    assert d['orders_submitted']==0 and d['account']['active']
    assert 'DO_NOT_EXPORT' not in json.dumps(d)
    c=Client();c._base_url='https://api.alpaca.markets'
    with pytest.raises(PlanningError):probe(c,now,lambda feed:Reader())


def test_screened_active_integration_and_single_state_store(tmp_path):
    from tradinglab.candlestick_engine.engine import analyze_screened_bars
    from tradinglab.candlestick_engine.screener import ScreenResult,Candidate
    from tradinglab.candlestick_engine.position_manager import ACTIVE_POLICY
    from tradinglab.candlestick_engine.state_store import StateStore
    from tradinglab.candlestick_engine.state_manager import StateError
    f=hammer();now=f.index[-1]+pd.Timedelta('5m');start=now-pd.Timedelta(minutes=10)
    f.attrs.update(feed='us',asset_class='CRYPTO',symbol='BTC/USD')
    screen=ScreenResult(start,start,'CRYPTO','us',start,'test',(Candidate('BTC/USD'),),())
    rows=analyze_screened_bars(f,screen,symbol='BTC/USD',timeframe='5m',as_of=now)
    assert rows.iloc[-1].setup_status=='VALID_SETUP'
    assert (rows.bar_end>start).all()
    with pytest.raises(ValueError,match='not selected'):
        analyze_screened_bars(f,screen,symbol='ETH/USD',timeframe='5m',as_of=now)
    r=AssetRules('BTC/USD','CRYPTO',True,True,min_order_size=D('.001'),min_trade_increment=D('.001'),price_increment=D('.01'))
    p=plan_research_signal(rows.iloc[-1],r,account_equity=6000,buying_power=6000,as_of=now,exit_policy=ACTIVE_POLICY)
    with StateStore(tmp_path/'one.sqlite') as sm:
        assert register_research_plan(sm,p,as_of=now,exit_policy=ACTIVE_POLICY,price_increment=D('.01'))==p.trade_id
        assert register_research_plan(sm,p,as_of=now,exit_policy=ACTIVE_POLICY,price_increment=D('.01'))==p.trade_id
        assert sm.snapshot(p.trade_id)['active_position'] is not None
        assert not sm.pending_intents()
