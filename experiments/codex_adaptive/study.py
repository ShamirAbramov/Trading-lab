"""Offline diagnostic. No live hooks. Run with a local syncster SPY parquet."""
import sys
import hashlib
from pathlib import Path
import duckdb
import exchange_calendars as xc
import pandas as pd
import numpy as np

DIGEST = '267e48ab348dcf71003d73247e7ac692c5c73fab176db9bd2248cdd16f0a2f2a'


def prices(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != DIGEST:
        raise ValueError('different snapshot')
    with duckdb.connect() as db:
        frame = db.execute("""SELECT ts, close FROM read_parquet(?)
            WHERE symbol='SPY' AND ts >= '2016-01-01 00:00:00+00'
            AND ts < '2024-01-01 00:00:00+00'""", [path]).df()
    minutes = frame.set_index('ts').close
    sessions = xc.get_calendar('XNYS', start='2016-01-01', end='2023-12-31').schedule
    last = minutes.reindex(sessions.close - pd.Timedelta(minutes=1))
    last.index = sessions.index
    missing = list(last[last.isna()].index.strftime('%Y-%m-%d'))
    if missing != ['2019-08-12'] or (last <= 0).any():
        raise ValueError(missing[:5])
    clean = last.dropna()
    # Exclude the return spanning a missing close from both training and vol.
    clean.attrs["gaps"] = list(last.index[last.shift().isna() & last.notna()][1:])
    return clean


def net(weight, returns, cost):
    # Weight decided at t, traded at t+1 close, earns t+1 to t+2.
    delta = weight.diff().fillna(weight).abs()
    return weight * returns - cost * delta


def simulate(price, bps):
    if not price.index.is_unique or not price.index.is_monotonic_increasing:
        raise ValueError('invalid time grid')
    cost = bps / 10000
    ret = price.pct_change(fill_method=None)
    for gap in price.attrs.get("gaps", []):
        if gap in ret.index:
            ret.loc[gap] = np.nan
    regime = (price > price.rolling(200).mean()).astype(int)*2 + (
        ret.rolling(20).std()*np.sqrt(252) > .20).astype(int)
    regime = regime.where(ret.rolling(20).count()==20, -1)
    signals = pd.DataFrame({'trend':price > price.rolling(50).mean(),
                            'revert':price < price.rolling(5).mean()}).astype(float)
    # Row indexed by decision date. Outcomes are available two sessions later.
    outcome = ret.shift(-2)
    history = signals.apply(lambda w: net(w, outcome, cost))
    choices = {}
    for i in range(199 + 756 + 2, len(price)-2):
        date = price.index[i]
        if date.month == price.index[i-1].month:
            continue
        # Last usable label ends the day before the decision.
        past = history.iloc[i-758:i-2].dropna()
        past = past[regime.loc[past.index] >= 0]
        for state in [0,1,2,3,'all']:
            pool = past if state == 'all' else past[regime.loc[past.index] == state]
            score = pool.mean()
            choices.setdefault(date,{})[state] = (score.idxmax() if len(pool)>=40
                                                   and score.max()>0 else 'cash')
    if not choices:
        raise ValueError('insufficient history')
    decisions = signals.loc[min(choices):].iloc[:-2].copy()
    decisions['cash'] = 0.
    log = pd.DataFrame(choices).T.reindex(decisions.index).ffill()
    state = regime.loc[decisions.index]
    if outcome.loc[decisions.index].isna().any() or (state<0).any():
        raise ValueError('missing evaluation session')
    picked = [log.at[t,s] for t,s in state.items()]
    def weights(keys):
        return [decisions.at[t,k] for t,k in zip(decisions.index,keys)]
    decisions['adaptive'] = weights(picked)
    decisions['global'] = weights(log['all'])
    decisions['blend'] = (decisions.trend + decisions.revert)/2
    decisions['hold'] = 1.
    # Ex-post diagnostic only. Not a tradable benchmark.
    decisions['matched'] = decisions.adaptive.mean()
    decisions = decisions.drop(columns='cash')
    pnl = decisions.apply(lambda w:net(w,outcome.loc[w.index],cost))
    # Flat at the end, including liquidation costs.
    pnl.iloc[-1] -= decisions.iloc[-1]*cost
    audit = pd.DataFrame({'state':state, 'choice':picked, 'global_choice':log['all'],
                          'fill':price.index.to_series().shift(-1),
                          'known':price.index.to_series().shift(-2)},index=decisions.index)
    return decisions,pnl,audit


def report(price,bps):
    w,r,a = simulate(price,bps)
    wealth = (1+r).cumprod()
    stats = pd.DataFrame({'total_pct':100*(wealth.iloc[-1]-1),
                          'dd_pct':100*(wealth/wealth.cummax().clip(lower=1)-1).min(),
                          'exposure_pct':100*w.mean(),
                          'one_way':w.diff().abs().sum()+w.iloc[0]+w.iloc[-1]})
    print(bps,'bps',len(r),'sessions',a['fill'].iloc[0],a.known.iloc[-1])
    print(stats.round(2).to_string())
    if bps!=10:
        return
    print('decisions',a.choice.value_counts().to_dict())
    print('annual net % by realization year')
    print((((1+r).groupby(a.known.dt.year).prod()-1)*100).round(2).to_string())
    # Paired circular 20-session blocks. Descriptive, no multiple-test adjustment.
    rng=np.random.default_rng(42)
    starts=rng.integers(len(r),size=(3000,(len(r)+19)//20))
    idx=((starts[:,:,None]+np.arange(20))%len(r)).reshape(len(starts),-1)[:,:len(r)]
    for baseline in ['blend','global','hold','trend','matched']:
        delta=(r.adaptive-r[baseline]).to_numpy()*10000
        print('daily delta bp vs',baseline,round(delta.mean(),3),
              '95% interval', np.quantile(delta[idx].mean(1),[.025,.975]).round(3))
    changed=a.state.ne(a.state.shift())
    changed.iloc[0]=False
    print('transition vs stable (count, mean delta bp vs blend)')
    print(((r.adaptive-r.blend)*10000).groupby(changed).agg(['count','mean']))
    for fee in (0,25):
        frozen=net(w.adaptive, price.pct_change().shift(-2).loc[w.index],fee/10000)
        frozen.iloc[-1]-=w.adaptive.iloc[-1]*fee/10000
        print('fixed base decisions at',fee,'bp:', round(((1+frozen).prod()-1)*100,2))
    pd.concat([a,w.drop(columns='matched').add_prefix('weight_'),
               r.drop(columns='matched').add_prefix('net_')],axis=1).to_csv('audit.csv')


if __name__=='__main__':
    series=prices(sys.argv[1])
    for fee in (0,10,25):
        report(series,fee)
