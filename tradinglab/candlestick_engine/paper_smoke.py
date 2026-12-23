"""Read-only, opt-in Alpaca paper-account and data eligibility probe [DOT].

Never submits/cancels orders; emits only aggregate availability and asset rule
presence, never account ID, balances, keys or any raw market records.
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .alpaca_executor import assert_paper_client
from .data_client import AlpacaBarDataClient


def _failure(exc):
    code=getattr(exc,'status_code',None)
    return dict(status='UNAVAILABLE',error_type=type(exc).__name__,http_status=code if isinstance(code,int) else None)


def probe(client, now, data_factory):
    assert_paper_client(client)
    result=dict(mode='PAPER_READ_ONLY',trading_enabled=False,is_simulated_fill=False,orders_submitted=0)
    try:
        account=client.get_account()
        status=str(getattr(getattr(account,'status',None),'value',getattr(account,'status','')))
        result['account']=dict(status='VERIFIED',active=status.upper()=='ACTIVE',trading_blocked=bool(getattr(account,'trading_blocked',True)))
    except Exception as exc:result['account']=_failure(exc)
    result['assets']={}
    for sym in ('AAPL','BTC/USD'):
        try:
            asset=client.get_asset(sym)
            cls=str(getattr(getattr(asset,'asset_class',None),'value',getattr(asset,'asset_class','')))
            result['assets'][sym]=dict(status='VERIFIED',asset_class=cls,tradable=bool(getattr(asset,'tradable',False)),
                fractionable=bool(getattr(asset,'fractionable',False)),increment_fields_present={k:getattr(asset,k,None) is not None for k in ('min_order_size','min_trade_increment','price_increment')})
        except Exception as exc:result['assets'][sym]=_failure(exc)
    result['market_data']={}
    for name,kind,sym,feed in [('SIP','EQUITY','SPY','sip'),('IEX','EQUITY','SPY','iex'),('CRYPTO','CRYPTO','BTC/USD',None)]:
        try:
            reader=data_factory(feed)
            frame=reader.historical(sym,kind,'5m',now-timedelta(minutes=40),now,now)[sym]
            result['market_data'][name]=dict(status='VERIFIED' if len(frame) else 'NO_COMPLETE_BARS',closed_bars=len(frame),
                missing_buckets=frame.attrs.get('missing_buckets'),market_scope=frame.attrs.get('market_scope'))
        except Exception as exc:result['market_data'][name]=_failure(exc)
    return result


def main():
    out=Path('out/candlestick_paper_smoke_dot.json');out.parent.mkdir(exist_ok=True)
    key,secret=os.environ.get('ALPACA_API_KEY_ID'),os.environ.get('ALPACA_API_SECRET_KEY')
    if not key or not secret:
        result=dict(mode='PAPER_READ_ONLY',status='NOT_AVAILABLE',reason='Alpaca credential pair not configured',trading_enabled=False,orders_submitted=0)
    else:
        from alpaca.trading.client import TradingClient
        client=TradingClient(key,secret,paper=True)
        result=probe(client,datetime.now(timezone.utc),lambda feed:AlpacaBarDataClient(stock_feed=feed,api_key=key,secret_key=secret))
    out.write_text(json.dumps(result,indent=2,allow_nan=False));print('PAPER_SMOKE_JSON',json.dumps(result,allow_nan=False),flush=True)

if __name__=='__main__':main()
