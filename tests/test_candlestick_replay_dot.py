"""Replay tests: no same-bar entry, cash cap, conservative scale execution [DOT]."""
from datetime import datetime,timedelta,timezone
from tradinglab.core.bars import Bar
from tradinglab.candlestick_engine.replay import Candidate,find_entry,exit_paths,run_portfolio

T=datetime(2026,12,23,15,0,tzinfo=timezone.utc)
M=timedelta(minutes=1)

def test_entry_requires_next_open_within_limit_and_ttl():
    bs=[Bar(T,100,100.1,99.99,100.02,100),Bar(T+M,100.04,100.06,100.01,100.05,100),Bar(T+2*M,100.05,100.08,100.03,100.06,100)]
    z,why=find_entry(bs,T,T+timedelta(hours=1),100,99.8,.1)
    assert z[0]==1 and why=='triggered_next_open'
    bs[1]=Bar(T+M,101,101.1,100.9,101,100)
    z,why=find_entry(bs,T,T+timedelta(hours=1),100,99.8,.1)
    assert z is None and why=='missed_or_retraced_trigger'


def test_scale_uses_next_observed_open_not_high():
    t=T; close=T+timedelta(minutes=25)
    # 100/99=1R. First bar reaches +1.5R and +3.5R, then closes below those highs.
    bars=[Bar(t+k*M,100,103.6,99.5,100.8,100) for k in range(5)]
    bars += [Bar(t+5*M,100.8,101.2,100.1,100.9,100)]+[Bar(t+k*M,100.9,101.2,100.5,101,100) for k in range(6,25)]
    atr={t+timedelta(minutes=k):.5 for k in (0,5,10,15,20)}
    fixed,active=exit_paths(bars,0,100.,99.,atr,close)
    assert fixed[0][1]==102. and fixed[0][3]=='target_2R'
    assert active[0][3]=='scale_next_open' and active[0][1]==100.8 and active[0][0]==.5
    assert sum(x[0] for x in active)==1


def test_same_closed_bar_stop_takes_priority():
    close=T+timedelta(minutes=20)
    bs=[Bar(T+k*M,100,104,98.5,101,100) for k in range(20)]
    fixed,active=exit_paths(bs,0,100.,99.,{T+timedelta(minutes=k):.5 for k in (0,5,10,15)},close)
    assert fixed[0][3]=='stop' and active[0][3]=='stop'
    assert fixed[0][1]==99 and active[0][1]==99


def test_global_cap_not_reallocated_by_later_winner():
    day='2026-12-23';loser=((1.,99.,T+M,'stop'),);winner=((1.,110.,T+10*M,'target'),)
    def c(sym,t,path):return Candidate(sym,day,sym,'hammer',t,100.,99.,True,path,path)
    r=run_portfolio([c('A',T,loser),c('B',T,loser),c('C',T+2*M,winner)],[day],'fixed',False,10)
    assert r['trades']==2 and r['return_pct']<0 and r['rejected']['daily_cap']==1
