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
    # Exploratory v2, fixed specification before execution.
    trend=s.pct_change(20,fill_method=None)
    daily=s.pct_change(fill_method=None)
    valid=s.rolling(21).count().eq(21)
    regime=pd.Series(np.select([trend>.02,trend<-.02],['up','down'],default='range'),index=s.index)
    pos=pd.DataFrame({'momentum':(trend>0).astype(float),'reversal':(daily<0).astype(float),'long':1.,'cash':0.},index=s.index)
    pos.loc[~valid,:]=0.
    gross=s.shift(-2)/s.shift(-1)-1
    # Standalone strategy historical returns, one-way cost per exposure change.
    histnet=pos.mul(gross,axis=0)-pos.diff().abs().fillna(pos)*.0005
    histnet=histnet.where(gross.notna(),np.nan)
    frozen=histnet.loc[histnet.index.year<2019].iloc[:-2].mean().idxmax()
    prev=dict.fromkeys(['adaptive','frozen','equal',*pos.columns],0.)
    rows=[]
    for i in range(len(s)-2):
        if s.index[i].year<2019: continue
        past=histnet.iloc[:max(0,i-2)]
        local=past.loc[regime.reindex(past.index)==regime.iloc[i]].dropna()
        pick='cash'
        if valid.iloc[i] and len(local)>=60:
            # Nonoverlapping 20-observation blocks, conservative heuristic only.
            blocks=local.groupby(np.arange(len(local))//20).mean()
            if len(blocks)>=3:
                score=blocks.mean()-1.96*blocks.std()/np.sqrt(len(blocks))
                if score.max()>0: pick=score.idxmax()
        targets=pos.iloc[i].to_dict()
        targets.update(adaptive=targets[pick],frozen=targets[frozen],equal=np.mean([targets[k] for k in ['momentum','reversal','long']]))
        row={'pick':pick,'missing_outcome':not np.isfinite(gross.iloc[i])}
        for k,p in targets.items():
            # Missing marks are unresolved, never silently counted as zero.
            row[k]=p*gross.iloc[i]-.0005*abs(p-prev[k]) if np.isfinite(gross.iloc[i]) else np.nan
            prev[k]=p
        rows.append(row)
    f=pd.DataFrame(rows)
    print('decisions',len(f),'missing outcomes',int(f.missing_outcome.sum()),'choices',f.pick.value_counts().to_dict(),'frozen',frozen)
    cols=list(prev)
    print('observed interval mean',f[cols].mean().to_dict())
    print('observed interval coverage',f[cols].count().to_dict())
    print('No full-period compounded return if any marks missing; no promotion. Proxy close fills, no dividends, assumed 5bp one way, no terminal liquidation, block heuristic not formal inference.')

if __name__=='__main__':
    run(prices(sys.argv[1]))
