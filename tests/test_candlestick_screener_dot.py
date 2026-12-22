"""[DOT] Dynamic universe tests; all SDK calls mocked."""
from types import SimpleNamespace
from enum import Enum

import pandas as pd
import pytest

from tradinglab.candlestick_engine import screener as s
from tradinglab.core import calendar

NOW=pd.Timestamp("2026-12-22T14:15:30Z")
CUTOFF=NOW.floor("min")
CRYPTO_NOW=pd.Timestamp("2026-12-22T16:01Z")


def asset(symbol, kind="us_equity", **kwargs):
    return dict(symbol=symbol,asset_class=kind,status="active",tradable=True,
                fractionable=True,shortable=True,easy_to_borrow=True,**kwargs)


def frame(idx,price=100.,volume=1_000_000.,width=3.):
    return pd.DataFrame(dict(open=price,high=price+width,low=price-width,close=price,volume=volume),index=idx)


def equity_evidence(gap=2., rvol=1., missing_baseline=False, feed="sip"):
    day=NOW.tz_convert("America/New_York").date()
    dates=s._previous(day,21)
    daily=frame(pd.DatetimeIndex([pd.Timestamp(calendar.session(d)[0]).tz_convert("UTC") for d in dates]))
    n=314 if feed!="delayed_sip" else 299
    idx=pd.date_range(s._local(day,4),periods=n,freq="min")
    pm=frame(idx,price=100+gap,volume=100*rvol,width=1)
    if not missing_baseline:
        hist=[frame(pd.date_range(s._local(d,4),periods=n,freq="min"),volume=100,width=1)
              for d in dates[-20:]]
        pm=pd.concat(hist+[pm])
    return s.Evidence(feed,NOW,daily=daily,premarket=pm)


def result(symbols,evidence,capacity=50,**kwargs):
    return s.screen(s.AssetSnapshot(tuple(symbols),NOW,"EQUITY"),evidence,NOW,"sip",s.ScreenerConfig(capacity,**kwargs))


def test_equity_ranking_and_capacity():
    r=result([asset("A"),asset("B"),asset("C")],
             {"A":equity_evidence(gap=3),"B":equity_evidence(gap=5),"C":equity_evidence(gap=0,rvol=2)},capacity=2)
    assert [x.symbol for x in r.active_watch]==["B","A"]
    assert r.blocked_watch[0].reject_reason=="SUBSCRIPTION_CAPACITY"
    assert all(x.status=="WATCH_ONLY" and not x.is_simulated_fill for x in r.active_watch)
    assert not r.trading_enabled


def test_gap_works_without_rvol_missing_evidence_explicit():
    r=result([asset("A"),asset("B"),asset("C")],{
        "A":equity_evidence(gap=1.6,missing_baseline=True),
        "B":equity_evidence(gap=.5,missing_baseline=True)})
    assert [x.symbol for x in r.active_watch]==["A"]
    assert "premarket_rvol" not in r.active_watch[0].metrics
    assert {c.symbol:c.reject_reason for c in r.blocked_watch}=={"B":"MISSING_PREMARKET_RVOL_OR_GAP","C":"MISSING_EVIDENCE"}


def test_weak_filters_and_future_data():
    ev=equity_evidence()
    ev.daily.loc[:,"volume"]=100
    assert result([asset("A")],{"A":ev}).blocked_watch[0].reject_reason=="LOW_DAILY_DOLLAR_VOLUME"
    ev=s.Evidence("sip",NOW+pd.Timedelta(seconds=1),daily=equity_evidence().daily)
    assert result([asset("A")],{"A":ev}).blocked_watch[0].reject_reason=="FUTURE_EVIDENCE"
    assert result([asset("A")],{"A":equity_evidence(feed="iex")}).blocked_watch[0].reject_reason=="FEED_MISMATCH"


def test_future_bars_never_change_score():
    e=equity_evidence(gap=2)
    r=result([asset("A")],{"A":e})
    p=pd.concat([e.premarket,frame(pd.DatetimeIndex([CUTOFF]),price=200)])
    d=pd.concat([e.daily,frame(pd.DatetimeIndex([CUTOFF+pd.Timedelta(minutes=15)]),price=999)])
    r2=result([asset("A")],{"A":s.Evidence("sip",NOW,daily=d,premarket=p)})
    assert r.active_watch[0].metrics==r2.active_watch[0].metrics


def test_short_and_fractionable_metadata():
    a=asset("A"); a["easy_to_borrow"]=False
    b=asset("B"); b["fractionable"]=False
    c=asset("C"); c["tradable"]=False
    r=result([a,b,c],{},require_shortable=True,require_fractionable=True)
    assert {x.reject_reason for x in r.blocked_watch}=={"NOT_CONFIRMED_EASY_TO_BORROW","NOT_FRACTIONABLE","NOT_ACTIVE_TRADABLE"}


def test_conflicting_asset_and_current_snapshot_not_historical():
    a=asset("A"); b=asset("A"); b["tradable"]=False
    assert result([a,b],{}).blocked_watch[0].reject_reason=="CONFLICTING_ASSET_METADATA"
    with pytest.raises(ValueError,match="not observed"):
        s.screen(s.AssetSnapshot((a,),NOW+pd.Timedelta(days=1),"EQUITY"),{},NOW,"sip",s.ScreenerConfig(50))
    with pytest.raises(ValueError,match="09:15"):
        s.screen(s.AssetSnapshot((a,),NOW,"EQUITY"),{},NOW+pd.Timedelta(minutes=1),"sip",s.ScreenerConfig(50))


def test_delayed_scope_and_staleness():
    e=equity_evidence(feed="delayed_sip")
    r=s.screen(s.AssetSnapshot((asset("A"),),NOW,"EQUITY"),{"A":e},NOW,"delayed_sip",s.ScreenerConfig(50))
    assert r.active_watch[0].metrics["premarket_quote_age_minutes"]==16
    assert r.feed=="delayed_sip"


def test_crypto_usd_liquidity_atr_and_missing():
    idx=pd.date_range("2026-12-20T04:00Z",periods=60,freq="h")
    good=s.Evidence("us",CRYPTO_NOW,hourly=frame(idx,volume=100_000))
    low=s.Evidence("us",CRYPTO_NOW,hourly=frame(idx,volume=1))
    bad=s.Evidence("us",CRYPTO_NOW,hourly=frame(idx[:-1]))
    r=s.screen(s.AssetSnapshot(tuple(asset(x,"crypto") for x in ("BTC/USD","ETH/USD","DOGE/USD","ETH/BTC")),CRYPTO_NOW,"CRYPTO"),
               {"BTC/USD":good,"ETH/USD":low,"DOGE/USD":bad},CRYPTO_NOW,"us",s.ScreenerConfig(50))
    assert [c.symbol for c in r.active_watch]==["BTC/USD"]
    assert r.active_watch[0].metrics["atr14_4h_pct"]==6
    assert {c.symbol:c.reject_reason for c in r.blocked_watch}=={"DOGE/USD":"MISSING_60_CLOSED_HOURS","ETH/BTC":"NOT_USD_PAIR","ETH/USD":"LOW_24H_DOLLAR_VOLUME"}


def test_subscription_diff_pinned_dedup_remove_first():
    d=s.subscription_diff(["A","B","A"],["C","D","C"],capacity=2,asset_class="EQUITY",pinned=["B"])
    assert d.keep==("B",) and d.unsubscribe==("A",) and d.subscribe==("C",)
    assert d.desired==("B","C")
    with pytest.raises(ValueError,match="pinned"):
        s.subscription_diff([],["C"],capacity=1,asset_class="EQUITY",pinned=["A","B"])


def test_sdk_get_all_assets(monkeypatch):
    classes=SimpleNamespace(US_EQUITY="us_equity",CRYPTO="crypto")
    statuses=SimpleNamespace(ACTIVE="active")
    monkeypatch.setattr(s,"_asset_sdk",lambda:(classes,statuses,SimpleNamespace))
    class Client:
        def get_all_assets(self,req):
            assert req.asset_class=="us_equity" and req.status=="active"
            return [asset("A")]
    a=s.discover_assets(Client(),"EQUITY",clock=lambda: NOW)
    assert a.records[0]["symbol"]=="A" and a.observed_at==NOW


def test_equity_collector_mock_sdk_and_actual_cutoffs(monkeypatch):
    class Feed(Enum):
        SIP="sip"
    sdk=SimpleNamespace(DataFeed=Feed,Adjustment=SimpleNamespace(RAW="raw"),
                        TimeFrame=SimpleNamespace(Day="day",Minute="minute"),
                        StockBarsRequest=SimpleNamespace)
    monkeypatch.setattr(s.AlpacaBarDataClient,"_sdk",staticmethod(lambda:sdk))
    day=NOW.tz_convert("America/New_York").date()
    dates=s._previous(day,21)
    def bar(t):
        return dict(S="A",t=t,o=100,h=103,l=97,c=100,v=100_000)
    class Client:
        def get_stock_bars(self,req):
            assert req.feed==Feed.SIP and req.adjustment=="raw" and req.asof=="-"
            if req.timeframe=="day":
                assert pd.Timestamp(req.end)<CUTOFF
                rows=[bar(s._local(d,0)) for d in dates]
            else:
                assert pd.Timestamp(req.end)==CUTOFF-pd.Timedelta(minutes=2)
                rows=[bar(CUTOFF-pd.Timedelta(minutes=2)),bar(CUTOFF)]
            return SimpleNamespace(data={"A":rows})
    ev=s.collect_equity_evidence(Client(),["A"],NOW,"sip",clock=lambda:NOW)
    assert len(ev["A"].daily)==21 and len(ev["A"].premarket)==1
    assert ev["A"].observed_at==NOW
    assert ev["A"].daily.index[-1]==s._local(dates[-1],9,30)


def test_crypto_collector_reuses_data_adapter():
    class Client:
        def historical(self,symbols,asset_class,timeframe,start,end,as_of):
            assert asset_class=="CRYPTO" and timeframe=="1h"
            assert end-start==pd.Timedelta(hours=60)
            assert end==pd.Timestamp("2026-12-22T16:00Z")
            return {"BTC/USD":frame(pd.date_range(start,periods=60,freq="h"))}
    e=s.collect_crypto_evidence(Client(),["BTC/USD"],CRYPTO_NOW,clock=lambda:CRYPTO_NOW)
    assert len(e["BTC/USD"].hourly)==60
    assert e["BTC/USD"].feed=="us"
