import pandas as pd
import pytest
from datetime import datetime,date,timedelta,timezone
from types import SimpleNamespace
from tradinglab.core.bars import Bar
from tradinglab.core import calendar
from tradinglab.candlestick_engine.alpha_enhancements import prepare_alpha_tape
from tradinglab.candlestick_engine.backtest.ablation_study import (
    next_open, in_session_window, factor_masks, aligned_hourly_gate, raw_long,
    study, ARMS, ENTRIES, EXITS, TIMEFRAMES, make_features,
)
from tradinglab.vwap_pullback_data import SessionData

T=datetime(2025,1,2,14,30,tzinfo=timezone.utc)
M=timedelta(minutes=1)

def session(day=date(2025,1,2)):
    a,b=calendar.session(day)
    a=a.astimezone(timezone.utc);b=b.astimezone(timezone.utc);n=int((b-a)/M)
    bars=tuple(Bar(a+i*M,100,101,99,100.5,1000) for i in range(n))
    return SessionData("SPY",day,a,b,bars,"complete",n,n,0,0,0,0)

def test_signal_next_open_not_prior_close():
    s=session()
    r,why=next_open(s,T+15*M,99,1)
    assert r[0]==15 and r[1]==100 and why=="next_open"
    assert next_open(s,T+15*M,101,1)[0] is None

def test_lunch_window_boundaries():
    assert in_session_window(T+134*M)
    assert not in_session_window(T+135*M)
    assert not in_session_window(T+269*M)
    assert in_session_window(T+270*M)

def test_independent_masks_no_stacked_baseline():
    ss=[session(d) for d in calendar.trading_days(date(2025,1,2),date(2025,2,28))]
    f=make_features(ss,15);hour=prepare_alpha_tape(make_features(ss,5),"EQUITY",source_minutes=5)
    f.loc[f.index[-1],"rvol"]=0
    masks=factor_masks(f,hour)
    assert masks["raw"].all() and not masks["rvol"].iloc[-1]
    assert set(masks)==set(ARMS)
    # Prefix invariance: future hourly rows cannot change earlier MTF.
    prefix=f.iloc[:200]
    assert aligned_hourly_gate(prefix,hour).equals(aligned_hourly_gate(f,hour).iloc[:200])

def test_raw_hammer_has_no_countertrend_requirement():
    ss=[session(d) for d in calendar.trading_days(date(2025,1,2),date(2025,2,28))]
    f=make_features(ss,15)
    i=f.index[-1]
    f.loc[i,["body_ratio","body","lower_wick","upper_wick","price_range","atr_14","warmup_ready"]]=[.2,.2,.79,.01,1.,1.,True]
    f.loc[i,"close_lag1"]=1000
    raw,hammer,_=raw_long(f)
    assert raw.iloc[-1] and hammer.iloc[-1]

def test_empty_study_reports_low_sample_without_false_pf():
    r=study([],start="2025-01-02",end="2025-01-03")
    assert len(r["results"])==len(ARMS)*len(TIMEFRAMES)*len(ENTRIES)*len(EXITS)
    assert not r["promotion_eligible"] and not r["trading_enabled"]
    for row in r["results"]:
        assert len(row["costs"])==2
        for result in row["costs"].values():
            assert result["count"]==0 and result["pf"] is None and result["return_pct"] is None
            assert result["sample_status"]=="LOW_SAMPLE_LT_200"

def test_real_15m_candidate_then_hourly_period_bound_survives():
    """Regression: former loop replaced period end string with signal timestamp."""
    from dataclasses import replace
    from tradinglab.candlestick_engine.backtest.ablation_study import prepare_candidates
    ss=[session(d) for d in calendar.trading_days(date(2025,1,2),date(2025,1,10))]
    s=ss[-1]
    bs=list(s.bars)
    # Genuine 15m hammer with long lower wick, small body and finite prior ATR.
    for j in range(60,75):
        px=100.0 if j<74 else 100.1
        bs[j]=Bar(bs[j].time,100.,100.15,94. if j==65 else 99.95,px,1000)
    ss[-1]=replace(s,bars=tuple(bs))
    candidates,counts=prepare_candidates(ss,start="2025-01-02",end="2025-01-10")
    assert counts["15:raw_signals"]>=1
    assert candidates[(15,"next_open","raw")]
    assert "60:raw_signals" in counts


def test_raw_prior_price_screen_requires_observed_prior_and_excludes_below_floor():
    from dataclasses import replace
    from tradinglab.candlestick_engine.backtest.ablation_study import prepare_candidates
    ss=[session(d) for d in calendar.trading_days(date(2025,1,2),date(2025,1,10))]
    s=ss[-1];bs=list(s.bars)
    for j in range(60,75):
        bs[j]=Bar(bs[j].time,100.,100.15,94. if j==65 else 99.95,100. if j<74 else 100.1,1000)
    rank={str(s.session_date):{"SPY"}}
    def run(prior):
        data=ss[:-1]+[replace(s,bars=tuple(bs),prior_close=prior)]
        return prepare_candidates(data,rank,start="2025-01-02",end="2025-01-10",raw_price_floor=15.)
    a,ac=run(None);b,bc=run(14.99);c,cc=run(15.)
    assert not a[(15,"next_open","raw")] and ac["raw_prior_price_missing"]>=1
    assert not b[(15,"next_open","raw")] and bc["raw_prior_price_below_floor"]>=1
    assert c[(15,"next_open","raw")]
