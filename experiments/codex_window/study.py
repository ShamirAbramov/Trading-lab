"""Development-only SPY breakout probability. No network or production dependencies."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
import duckdb
import exchange_calendars as xc

DIGEST = '267e48ab348dcf71003d73247e7ac692c5c73fab176db9bd2248cdd16f0a2f2a'
END = pd.Timestamp('2024-01-01')


def prices(path, *, symbol='SPY', digest=DIGEST):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError('unexpected snapshot')
    sessions = xc.get_calendar('XNYS', start='2016-01-01', end='2023-12-31').schedule
    times = pd.DataFrame({'ts': sessions.close - pd.Timedelta(minutes=1)})
    with duckdb.connect() as db:
        db.register('times', times)
        data = db.execute("""SELECT t.ts, p.close FROM times t LEFT JOIN
             (SELECT ts,close FROM read_parquet(?) WHERE symbol=?
              AND ts>=TIMESTAMPTZ '2016-01-01 00:00:00+00'
              AND ts<TIMESTAMPTZ '2024-01-01 00:00:00+00') p
             ON p.ts=t.ts ORDER BY t.ts""", [str(path), symbol]).df()
    if len(data) != len(times) or data.ts.duplicated().any():
        raise ValueError('duplicate close')
    s = pd.Series(data.close.to_numpy(dtype=float), index=sessions.index)
    if (s.dropna() <= 0).any() or not np.isfinite(s.dropna()).all():
        raise ValueError('invalid price')
    return s


def examples(s):
    if not s.index.is_monotonic_increasing or not s.index.is_unique or s.index.max() >= END:
        raise ValueError('invalid development grid')
    high = s.rolling(20).max()
    ret = s.pct_change(fill_method=None)
    x = pd.DataFrame(dict(distance=s/high-1, one=ret,
                          five=s/s.shift(5)-1, vol=ret.rolling(20).std()))
    future = s.shift(-5).rolling(5).max()
    x['y'] = (future > high).where(future.notna()).astype(float)
    x['mature'] = s.index.to_series().shift(-5)
    return x.dropna()


def split(rows, year):
    return rows[rows.mature.dt.year < year], rows[rows.index.year == year]


def logistic(train, test, cols):
    x = train[cols].to_numpy()
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    def design(values):
        return np.column_stack([np.ones(len(values)), (values-mu)/sd])
    def prob(z):
        return 1/(1+np.exp(-np.clip(z,-40,40)))
    X = design(x)
    w = np.zeros(X.shape[1])
    penalty = np.eye(len(w))
    penalty[0,0] = 0
    for _ in range(50):
        p = prob(X @ w)
        step = np.linalg.solve(X.T @ ((p*(1-p))[:,None]*X) + penalty,
                               X.T @ (p-train.y.to_numpy()) + penalty @ w)
        w -= step
        if abs(step).max() < 1e-9:
            return prob(design(test[cols].to_numpy()) @ w)
    raise ValueError('no convergence')


def interval(diff):
    rng = np.random.default_rng(41)
    n = len(diff)
    means = []
    for _ in range(5000):
        starts = rng.integers(n, size=(n+19)//20)
        idx = ((starts[:,None]+np.arange(20))%n).ravel()[:n]
        means.append(diff[idx].mean())
    return np.quantile(means,[.025,.975])


def run(s):
    rows = examples(s)
    folds = []
    for year in range(2019,2024):
        train, test = split(rows,year)
        forecasts = pd.DataFrame(dict(base=train.y.mean(),
            distance=logistic(train,test,['distance']),
            full=logistic(train,test,['distance','one','five','vol'])),index=test.index)
        scores = forecasts.sub(test.y,axis=0)**2
        folds.append(scores)
        print(year,len(train),len(test),round(test.y.mean(),4),*scores.mean().round(6))
    scores = pd.concat(folds)
    ci = interval((scores.full-scores.distance).to_numpy())
    print('pooled',len(scores),*scores.mean().round(6))
    print('full minus distance',round((scores.full-scores.distance).mean(),6),ci)
    print('pass',scores.full.mean()<min(scores.base.mean(),scores.distance.mean()) and ci[1]<0)


if __name__ == '__main__':
    run(prices(sys.argv[1]))
