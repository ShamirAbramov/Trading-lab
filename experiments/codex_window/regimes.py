"""Sequential model selection from matured historical predictions only."""
import sys
import pandas as pd
import numpy as np
if __package__:
    from .study import prices, examples, split, logistic, interval
else:
    from study import prices, examples, split, logistic, interval


def classify(trend, vol, cutoff):
    return np.select([vol > cutoff, trend > .02, trend < -.02],
                     ['volatile', 'up', 'down'], default='range')


def choose(past):
    if len(past) < 50:
        return 'distance'
    return 'full' if past.full.mean() < past.distance.mean() else 'distance'


def evaluate(s, *, include_warmup=False, min_train=0):
    rows = examples(s)
    rows['trend'] = s.pct_change(20, fill_method=None).reindex(rows.index)
    history = []
    for year in range(2017, 2024):
        train, test = split(rows, year)
        if test.empty or len(train) < min_train or train.y.nunique() < 2:
            continue
        cutoff = train.vol.quantile(.75)
        regimes = classify(test.trend, test.vol, cutoff)
        past = pd.concat(history) if history else pd.DataFrame()
        if len(past):
            past = past[past.mature < pd.Timestamp(year, 1, 1)]
        global_choice = choose(past)
        picks = {r: choose(past[past.regime == r]) if len(past) else 'distance'
                 for r in set(regimes)}
        f = pd.DataFrame({'regime': regimes, 'mature': test.mature})
        f['pick'] = f.regime.map(picks)
        for name, cols in [('distance', ['distance']),
                           ('full', ['distance','one','five','vol'])]:
            f["p_"+name] = logistic(train, test, cols)
            f[name] = (f["p_"+name] - test.y)**2
        f["event"] = test.y
        f['adaptive'] = f.full.where(f.pick == 'full', f.distance)
        f['global_choice'] = f[global_choice]
        history.append(f)
    if not history:
        return pd.DataFrame()
    result = pd.concat(history)
    return result if include_warmup else result.loc['2019':]


if __name__ == '__main__':
    f = evaluate(prices(sys.argv[1]))
    cols = ['distance','full','global_choice','adaptive']
    print(f.groupby('regime')[cols].mean().round(6))
    print(pd.crosstab(f.regime,f.pick))
    print(f[cols].mean().round(6))
    for c in cols[:-1]:
        print(c, interval((f.adaptive-f[c]).to_numpy()))
