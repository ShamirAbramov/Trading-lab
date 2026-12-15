"""Weekly convex blending on matured development forecasts."""
import sys
import numpy as np
import pandas as pd
if __package__:
    from .weekly import evaluate, prices, weekly
else:
    from weekly import evaluate, prices, weekly


def weight(history):
    if len(history) < 50:
        return .5
    diff = history.p_full - history.p_distance
    residual = history.event - history.p_distance
    return float(np.clip((diff @ residual + .5)/(diff @ diff + 1),0,1))


def blend(history):
    scored = weekly(history)
    mondays = scored.index - pd.to_timedelta(scored.index.day_of_week, unit='D')
    w = pd.Series(index=scored.index, dtype=float)
    for day, group in scored.groupby(mondays):
        known = history[history.mature < day]
        weights = {name:weight(rows) for name,rows in known.groupby('regime')}
        w.loc[group.index] = group.regime.map(lambda name: weights.get(name,.5))
    scored['weight'] = w
    scored['p_blend'] = (1-w)*scored.p_distance + w*scored.p_full
    scored['p_equal'] = (scored.p_distance + scored.p_full)/2
    scored['p_weekly'] = scored.p_distance.where(scored.weekly_pick=='distance',scored.p_full)
    return scored


def report(f):
    cols = ['distance','full','weekly','equal','blend']
    p = f[['p_'+c for c in cols]].to_numpy()
    y = f.event.to_numpy()[:,None]
    if not (np.isfinite(p).all() and (p>=0).all() and (p<=1).all()):
        raise ValueError('invalid forecast')
    loss = (p-y)**2
    ece = []
    for pred in p.T:
        bins = np.minimum((10*pred).astype(int),9)
        ece.append(np.abs(np.bincount(bins,weights=pred-y[:,0])).sum()/len(f))
    print('events',int(y.sum()),len(y),y.mean())
    print(pd.DataFrame(dict(brier=loss.mean(0),avg_p=p.mean(0),ece10=ece),index=cols))
    delta = loss[:,[-1]]-loss[:,:-1]
    rng = np.random.default_rng(41)
    n = len(f)
    boot = []
    for _ in range(5000):
        start = rng.integers(n,size=(n+19)//20)
        idx = ((start[:,None]+np.arange(20))%n).ravel()[:n]
        boot.append(delta[idx].mean(axis=0))
    tail = .05/(2*delta.shape[1])
    lo, hi = np.quantile(boot,[tail,1-tail],axis=0)
    print(pd.DataFrame(dict(delta=delta.mean(0),low=lo,high=hi),index=cols[:-1]))
    print('pass',bool((hi<0).all()))
    print(f.groupby('regime').weight.agg(['count','mean','min','max']))


if __name__ == '__main__':
    s = prices(sys.argv[1])
    print('missing',s.index[s.isna()].tolist())
    report(blend(evaluate(s,include_warmup=True)))
