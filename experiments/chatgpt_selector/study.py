"""Development-only SPY daily strategy selector; no orders. Run with pandas, numpy, duckdb, exchange_calendars."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import hashlib
import duckdb
import exchange_calendars as xc

def prices(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != '267e48ab348dcf71003d73247e7ac692c5c73fab176db9bd2248cdd16f0a2f2a': raise ValueError('snapshot mismatch')
    sessions=xc.get_calendar('XNYS',start='2016-01-01',end='2023-12-31').schedule
    times=pd.DataFrame({'ts':sessions.close-pd.Timedelta(minutes=1)})
    with duckdb.connect() as db:
        db.register('times',times)
        f=db.execute("SELECT t.ts,p.close FROM times t LEFT JOIN (SELECT ts,close FROM read_parquet(?) WHERE symbol='SPY') p ON p.ts=t.ts ORDER BY t.ts",[path]).df()
    if len(f)!=len(times) or f.ts.duplicated().any(): raise ValueError('duplicate')
    return pd.Series(f.close.to_numpy(dtype=float),index=sessions.index)


def run(s):
    # Close signal, next close entry, following close exit; no same-close fill.
    trend=s.pct_change(20,fill_method=None)
    daily=s.pct_change(fill_method=None)
    regime=pd.Series(np.select([trend>.02,trend<-.02],['up','down'],default='range'),index=s.index)
    valid=trend.notna() & daily.notna() & s.shift(-1).notna() & s.shift(-2).notna()
    positions=pd.DataFrame({'momentum':(trend>0).astype(float),'reversal':(daily<0).astype(float),'long':1.0,'cash':0.0},index=s.index)
    gross=s.shift(-2)/s.shift(-1)-1
    net=positions.mul(gross,axis=0)-positions*.001
    results=[]
    for i in range(252,len(s)-2):
        if not valid.iloc[i] or s.index[i].year<2019: continue
        # Strictly matured before decision; exclude i-2 as conservative.
        hist=net.iloc[:i-2].loc[valid.iloc[:i-2]]
        local=hist.loc[regime.reindex(hist.index)==regime.iloc[i]]
        if len(local)<60: pick='cash'
        else:
            score=local.mean()-1.96*local.std()/np.sqrt(len(local))
            pick=score.idxmax() if score.max()>0 else 'cash'
        fixed=hist.mean().idxmax()
        row=net.iloc[i].to_dict()
        row.update(adaptive=row[pick],trained_fixed=row[fixed],equal=net.iloc[i][['momentum','reversal','long']].mean(),pick=pick)
        results.append(row)
    f=pd.DataFrame(results)
    print('observations',len(f),'choices',f.pick.value_counts().to_dict())
    print('mean net daily',f.drop(columns='pick').mean().to_dict())
    print('compound',((1+f.drop(columns='pick')).prod()-1).to_dict())
    print('Exploratory only; assumed 10bp round trip, no intraday execution or statistical promotion.')

if __name__=='__main__':
    run(prices(sys.argv[1]))
