from datetime import datetime,timedelta,timezone
import pandas as pd
import pytest
from tradinglab.candlestick_engine.backtest.crypto_replay import complete_days,prep_entry,portfolio,prep_candidates
from tradinglab.candlestick_engine.replay import Candidate
from tradinglab.core.bars import Bar

T=datetime(2025,1,1,tzinfo=timezone.utc)
M=timedelta(minutes=1)
def frame():
    return pd.DataFrame({"open":100.,"high":101.,"low":99.,"close":100.1,"volume":10.},
                        index=pd.date_range(T,periods=1440,freq="min"))
def test_sparse_fail_closed():
    f=frame().drop(frame().index[100])
    rows,q=complete_days(f,"2025-01-01","2025-01-02")
    assert not rows and q=={"2025-01-01":"partial","2025-01-02":"missing"}
def test_complete_day_higher_tf():
    rows,q=complete_days(frame(),"2025-01-01","2025-01-01")
    c,counts=prep_candidates(rows,"BTC/USD")
    assert q=={"2025-01-01":"complete"}
    assert counts[15]["bars"]==96 and counts[60]["bars"]==24
    assert not c[15] and not c[60]
def test_entry_zero_volume_not_fill():
    b=[Bar(T,100,100.1,99.9,100.04,10),Bar(T+M,100.04,100.1,99.9,100.05,0)]
    c,reason=prep_entry(b,T,T+timedelta(days=1),100,99,.5,15)
    assert c is None and reason=="no_trade_evidence_next_minute"
    b[1]=Bar(T+M,100.04,100.1,99.9,100.05,2)
    c,reason=prep_entry(b,T,T+timedelta(days=1),100,99,.5,15)
    assert c[0]==1
def test_global_cap_and_fees():
    p=((1.,105.,T+M,"target"),)
    def c(sym):return Candidate(sym,"2025-01-01",sym,"hammer",T,100.,99.,True,p,p,1.6)
    cs=[c(x) for x in ("A","B","C")]
    r=portfolio(cs,"2025-01-01","2025-01-01",1.5,[])
    assert r["trades"]==2 and r["rejected"]["global_daily_cap"]==1
    assert 6000<r["observed_subset_end_usd"]<6200
    assert portfolio(cs,"2025-01-01","2025-01-01",1.8,[])["trades"]==0

def test_unresolved_earliest_candidate_does_not_release_capital_for_later_winner():
    unknown=Candidate("A","2025-01-01","a","hammer",T,100.,99.,True,(),(),2.)
    p=((1.,200.,T+2*M,"target"),)
    later=Candidate("B","2025-01-01","b","hammer",T+M,100.,99.,True,p,p,2.)
    r=portfolio([later,unknown],"2025-01-01","2025-01-01",1.5,[])
    assert r["status"]=="NOT_AVAILABLE" and r["return_pct"] is None

def test_loss_kill_latches_after_gap_loss_and_preserves_exits():
    p=((1.,50.,T+M,"stop_gap"),)
    # Stop initially near entry but actual adverse gap far below. First loses
    # more than the day threshold. A later winner must not be entered.
    a=Candidate("A","2025-01-01","a","hammer",T,100.,99.,True,p,p,2.)
    b=Candidate("B","2025-01-01","b","hammer",T+2*M,100.,99.,True,p,p,2.)
    r=portfolio([a,b],"2025-01-01","2025-01-01",1.5,[])
    assert r["trades"]==1 and r["rejected"]["loss_kill_latch"]==1

def test_ny_daily_cap_across_utc_midnight():
    at=T+timedelta(hours=23)
    def c(sym,t):
        p=((1.,103.,t+M,"target"),)
        return Candidate(sym,str(t.date()),sym,"hammer",t,100.,99.,True,p,p,2.)
    cs=[c("A",at),c("B",at+M),c("C",at+timedelta(hours=2))]
    r=portfolio(cs,"2025-01-01","2025-01-02",1.5,[])
    assert r["trades"]==2 and r["rejected"]["global_daily_cap"]==1
