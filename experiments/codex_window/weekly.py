"""Change selection cadence only. Daily regimes and annual model fits are unchanged."""
import sys
import numpy as np
import pandas as pd
if __package__:
    from .regimes import evaluate, prices, choose
else:
    from regimes import evaluate, prices, choose


def weekly(history):
    if not history.index.is_unique or not history.index.is_monotonic_increasing:
        raise ValueError('invalid decision dates')
    if not (history.mature > history.index).all():
        raise ValueError('invalid label availability')
    f = history.copy()
    monday = f.index - pd.to_timedelta(f.index.day_of_week, unit='D')
    picks = pd.Series(index=f.index, dtype='object')
    for start, group in f.groupby(monday):
        past = f.loc[f.mature < start]
        mapping = {name: choose(rows) for name, rows in past.groupby('regime')}
        picks.loc[group.index] = group.regime.map(lambda name: mapping.get(name, 'distance'))
    f['weekly_pick'] = picks
    f['weekly'] = f.full.where(picks == 'full', f.distance)
    return f.loc['2019':]


def compare(f):
    baselines = ['adaptive','distance','full']
    diff = f.weekly.to_numpy()[:,None] - f[baselines].to_numpy()
    rng = np.random.default_rng(41)
    n = len(f)
    samples = []
    for _ in range(5000):
        starts = rng.integers(n, size=(n+19)//20)
        idx = ((starts[:,None]+np.arange(20))%n).ravel()[:n]
        samples.append(diff[idx].mean(axis=0))
    tail = .05/(2*len(baselines))
    lo, hi = np.quantile(samples,[tail,1-tail],axis=0)
    return pd.DataFrame(dict(delta=diff.mean(axis=0),low=lo,high=hi),index=baselines)


if __name__ == '__main__':
    f = weekly(evaluate(prices(sys.argv[1]),include_warmup=True))
    print(len(f), f.weekly.mean(), (f.weekly_pick != f.pick).sum())
    print(f.groupby(f.index.year)[['weekly','adaptive','distance','full']].mean())
    stats = compare(f)
    print(stats)
    print('pass', bool((stats.high < 0).all()))
