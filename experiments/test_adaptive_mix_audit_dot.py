from datetime import datetime, timezone
import pandas as pd
import numpy as np
from .adaptive_mix_audit_dot import (Candidate, BAR, arrays, cash_ledger, crypto_candidates, stats, adaptive, MONTHS, coverage_months)


def ts(s):return pd.Timestamp(s).value

def test_never_select_later_winner_after_daily_slots_used():
    t=ts('2025-01-03T00:00:00')
    cs=[Candidate(t+i*BAR,'ABC'[i],t+(i+1)*BAR,-.09,'stop') for i in range(3)]
    cs.append(Candidate(t+100*BAR,'WIN',t+101*BAR,2.,'target'))
    m,q=cash_ledger(cs)
    assert q['fills']==3 and q['rejected']['daily_cap']==1
    assert m.iloc[0]<0


def test_same_slot_cannot_be_reallocated_on_same_timestamp():
    t=ts('2025-01-03T00:00:00')
    cs=[Candidate(t,s,t+BAR,.10,'target') for s in ('C','B','A','D')]
    m,q=cash_ledger(cs)
    assert q['fills']==3
    assert q['rejected']['daily_cap']==1
    assert abs(m.iloc[0]-.10)<1e-9
    _,two=cash_ledger(cs,cap=2)
    assert two['fills']==2


def test_same_symbol_open_and_concurrent_cap_across_midnight():
    t=ts('2025-01-03T23:50:00')
    cs=[Candidate(t,s,t+10*BAR,0.,'target') for s in ('A','B','C')]
    cs.extend([Candidate(t+3*BAR,'A',t+10*BAR,1.,'target'),Candidate(t+3*BAR,'D',t+10*BAR,1.,'target')])
    _,q=cash_ledger(cs)
    assert q['fills']==3
    assert q['rejected']['same_symbol_open']==1
    assert q['rejected']['concurrent_cap']==1


def test_same_bar_stop_and_penetration():
    t=pd.date_range('2025-01-03', periods=3, freq='5min',tz='UTC')
    # limit 97, opening gap to 95, stop 87.4, high also touches target: only the stop counts.
    f=pd.DataFrame(dict(t=t,open=[100,95,94],high=[100,110,96],low=[100,85,94],close=[100,94,95]))
    a=arrays(f)
    cs=crypto_candidates('A',a,(.03,.04,.08,1))
    assert len(cs)==1 and cs[0].reason=='same_bar_stop' and cs[0].net<-.08
    f.loc[1,['open','high','low','close']]=[99,100,97,99]
    f.loc[2,["open","high","low","close"]]=[99,100,98,99]
    assert not crypto_candidates('A',arrays(f),(.03,.04,.08,1))


def test_future_missing_bar_is_not_dropped_from_candidate_set():
    t=pd.to_datetime(['2025-01-03T00:00:00Z','2025-01-03T00:05:00Z','2025-01-03T00:15:00Z'])
    f=pd.DataFrame(dict(t=t,open=[100,97,98],high=[100,98,99],low=[100,96,97],close=[100,97,98]))
    c=crypto_candidates('A',arrays(f),(.03,.04,.08,1))
    assert len(c)==1 and c[0].reason=='unresolved_missing_bar' and c[0].net==-1
    _,q=cash_ledger(c)
    assert q['fills']==1 and q['exit_reasons']['unresolved_missing_bar']==1


def test_duplicates_and_missing_months_are_not_silently_zeroed():
    t=pd.to_datetime(['2025-01-03T00:00:00Z','2025-01-03T00:05:00Z','2025-01-03T00:05:00Z'])
    f=pd.DataFrame(dict(t=t,open=[100,97,97],high=[100,98,98],low=[100,96,96],close=[100,97,97]))
    a=arrays(f)
    assert a[-1]==2 and not crypto_candidates('A',a,(.03,.04,.08,1))
    s=pd.Series([.03,np.nan],index=pd.period_range('2025-01','2025-02',freq='M'))
    assert stats(s)['status']=='NOT_AVAILABLE'


def test_adaptive_choice_uses_only_past_and_missing_year_is_not_retuned_midyear():
    C=pd.DataFrame({'a':.01,'b':.005},index=MONTHS);N=pd.DataFrame({'x':.01},index=MONTHS)
    C.loc[pd.Period('2025-01',freq='M'),'b']=10
    _,p=adaptive(C,N,24,'year')
    assert p['2025-01'][0]=='a'
    C.loc['2023-08']=np.nan
    result,p=adaptive(C,N,24,'year')
    assert '2025-01' not in p and pd.isna(result.loc['2025-02'])


def test_sparse_crypto_days_are_not_complete_data():
    d=pd.date_range('2025-01-01','2025-01-31',freq='D',tz='UTC')
    df=pd.DataFrame(dict(t=d,open=100,high=101,low=99,close=100))
    covered,detail=coverage_months({'BTCUSDT':arrays(df)})
    assert pd.Period('2025-01','M') not in covered
    full=pd.date_range('2025-01-01','2025-02-01',inclusive='left',freq='5min',tz='UTC')
    df=pd.DataFrame(dict(t=full,open=100,high=101,low=99,close=100))
    covered,detail=coverage_months({'BTCUSDT':arrays(df)})
    assert pd.Period('2025-01','M') in covered
