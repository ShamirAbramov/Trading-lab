"""Development panel. Input is a local inventory, output is aggregate diagnostics."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
if __package__:
    from .blend import blend, evaluate, prices
else:
    from blend import blend, evaluate, prices

SECTORS = 'XLF XLK XLY XLP XLE XLU XLI XLV XLB XLC XLRE'.split()
STOCKS = 'AAPL MSFT NVDA AMZN GOOGL META JPM BAC GS XOM CVX JNJ PFE WMT KO PG CAT BA HD DIS'.split()
MODELS = ['distance','full','weekly','equal','blend']


def daily(data):
    return data.groupby(level=0)[MODELS + ['event','p_blend','p_full']].mean().sort_index()


def intervals(diffs, length, draws=10000):
    # Identical date draws across groups. Sample means via cumulative sums.
    n = len(diffs)
    rng = np.random.default_rng(41)
    x = diffs.to_numpy()
    if np.isinf(x).any() or np.isnan(x).all(axis=0).any() or length > n:
        raise ValueError('invalid date panel')
    x = np.column_stack([np.nan_to_num(x),np.isfinite(x)])
    cum = np.vstack([np.zeros(x.shape[1]), np.vstack([x,x[:length]]).cumsum(axis=0)])
    starts = rng.integers(n,size=(draws,(n+length-1)//length))
    ends = starts + length
    ends[:,-1] -= starts.shape[1]*length-n
    totals, counts = np.hsplit((cum[ends]-cum[starts]).sum(axis=1),2)
    if not counts.all():
        raise ValueError("empty resampled group")
    samples = totals/counts
    tail = .05/6
    return pd.DataFrame(np.quantile(samples,[tail,1-tail],axis=0).T,
                        columns=['low','high'],index=diffs.columns)


def assemble(root):
    manifest = pd.read_csv(root/'inventory/per_symbol.csv').set_index('symbol')
    if not manifest.index.is_unique:
        raise ValueError('ambiguous inventory')
    frames, audit = [], []
    for symbol in SECTORS+STOCKS:
        digest = manifest.at[symbol,'digest']
        s = prices(root/'raw'/f'{symbol}.parquet',symbol=symbol,digest=digest)
        h = evaluate(s,include_warmup=True,min_train=200)
        if h.empty or h.index.max().year < 2019:
            raise ValueError(f'no valid evaluation for {symbol}')
        f = blend(h)
        for name in MODELS:
            f[name] = (f['p_'+name]-f.event)**2
        if not np.isfinite(f[MODELS]).all().all():
            raise ValueError('nonfinite loss')
        f['symbol'] = symbol
        f['group'] = 'sector' if symbol in SECTORS else 'stock'
        frames.append(f)
        audit.append(dict(symbol=symbol,group=f.group.iloc[0],sha256=digest,
                          missing_closes_2016_23=int(s.isna().sum()),windows=len(f),
                          excluded=int(len(s.loc['2019':])-len(f)),events=int(f.event.sum()),
                          **f[MODELS].mean().to_dict()))
        print(symbol,len(f),flush=True)
    return pd.concat(frames),pd.DataFrame(audit)


def report(data, audit, out):
    out.mkdir(exist_ok=True)
    audit.to_csv(out/'assets.csv',index=False,float_format='%.8f')
    groups = {'all':daily(data),'sector':daily(data[data.group=='sector']),
              'stock':daily(data[data.group=='stock'])}
    diffs = pd.DataFrame({k:v.blend-v.full for k,v in groups.items()})
    print('missing group dates',diffs.isna().sum().to_dict())
    print('common dates only',diffs.dropna().mean())
    summary = pd.DataFrame({k:v.mean() for k,v in groups.items()}).T
    summary['dates'] = diffs.count()
    summary['delta'] = diffs.mean()
    for length in [10,20,40]:
        summary = summary.join(intervals(diffs,length).add_suffix(str(length)))
    summary.to_csv(out/'comparison.csv',float_format='%.8f')
    diffs.groupby(diffs.index.year).mean().to_csv(out/'years.csv',float_format='%.8f')
    print(summary.T)
    print(len(data),len(diffs),int(data.event.sum()),'pass',bool((summary.high20<0).all()))


if __name__ == '__main__':
    report(*assemble(Path(sys.argv[1])),Path(sys.argv[2]))
