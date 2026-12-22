"""Timestamp inventory only. No prices or outcomes, including in the holdout."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import duckdb
import exchange_calendars as xc
import numpy as np
import pandas as pd
if __package__:
    from .fetch import REV
else:
    from fetch import REV

BEGIN, END = '2006-12-15', '2026-12-14'


def calendar():
    s = xc.get_calendar('XNYS', start=BEGIN, end=END).schedule
    return s[['open', 'close']].copy()


def epoch_minute(values):
    return pd.DatetimeIndex(values).as_unit('s').asi8 // 60


def count_minutes(schedule, seconds):
    """Count unique minute starts. No filling, holidays or end-of-session bars."""
    start, end = epoch_minute(schedule.open), epoch_minute(schedule.close)
    if np.any(end <= start) or np.any(end[:-1] > start[1:]):
        raise ValueError('invalid or overlapping sessions')
    aligned = seconds[seconds % 60 == 0] // 60
    aligned.sort()
    ticks = np.unique(aligned)
    result = pd.DataFrame(index=schedule.index)
    result['expected'] = end - start
    result['seen'] = np.searchsorted(ticks, end) - np.searchsorted(ticks, start)
    result['duplicates'] = (np.searchsorted(aligned, end)
                            - np.searchsorted(aligned, start) - result.seen)
    result['absent'] = (result.seen == 0).astype(int)
    result['full_grid'] = (result.seen == result.expected).astype(int)
    result['partial'] = 1 - result.full_grid - result.absent
    result['unobserved'] = result.expected - result.seen
    return result


def summarize(counts):
    present = counts.index[counts.seen > 0]
    if not len(present):
        return dict(first=None, last=None, interior_unobserved=None)
    a,b = present.min(),present.max()
    return dict(first=str(a.date()), last=str(b.date()),
                pre_observation=int(counts.loc[counts.index<a].expected.sum()),
                post_observation=int(counts.loc[counts.index>b].expected.sum()),
                interior_unobserved=int(counts.loc[a:b].unobserved.sum()))


def inventory(metadata):
    if metadata['sha'] != REV:
        raise ValueError('wrong vendor revision')
    paths = [x['rfilename'] for x in metadata['siblings']
             if x['rfilename'].startswith('data/stocks/1m/') and x['rfilename'].endswith('.parquet')]
    out = {Path(p).stem:p for p in paths}
    if len(out) != len(paths):
        raise ValueError('ambiguous file name')
    return out


def audit(raw, metadata, target):
    target.mkdir(parents=True,exist_ok=True)
    s = calendar()
    catalog = inventory(json.loads(metadata.read_text()))
    summary,years,exceptions = [],[],[]
    with duckdb.connect() as db:
        db.execute('SET threads=2')
        for path in sorted(raw.glob('*.parquet')):
            symbol = path.stem
            if symbol not in catalog or not re.fullmatch(r'[A-Za-z0-9.-]+',symbol):
                raise ValueError('unrecognized symbol file')
            # Fractional timestamps never count as valid grid points.
            data = db.execute("""SELECT epoch(ts) AS seconds FROM read_parquet(?)
                WHERE symbol=? AND ts >= '2006-12-15 00:00:00+00'
                AND ts < '2026-12-15 00:00:00+00'""",[str(path),symbol]).fetchnumpy()
            counts = count_minutes(s,data['seconds'])
            summary.append(dict(symbol=symbol, **summarize(counts), **counts.sum().to_dict(),
                                digest=hashlib.sha256(path.read_bytes()).hexdigest()))
            if counts.seen.sum():
                within = counts.loc[counts.seen.gt(0).idxmax():counts.seen.gt(0)[::-1].idxmax()]
                flagged = within[(within.unobserved>0) | (within.duplicates>0)].copy()
                flagged['symbol'] = symbol
                exceptions.append(flagged.rename_axis('date').reset_index())
            year = counts.groupby(counts.index.year).sum()
            year['symbol'] = symbol
            years.append(year.rename_axis('year').reset_index())
    table = pd.DataFrame(summary)
    if table.empty:
        raise ValueError('no local files')
    if exceptions:
        pd.concat(exceptions).to_csv(target/'review_sessions.csv.gz',index=False)
    table.to_csv(target/'per_symbol.csv',index=False)
    pd.concat(years).to_csv(target/'per_year.csv',index=False)
    manifest = pd.DataFrame(sorted(catalog.items()),columns=['symbol','source_path'])
    manifest['local'] = manifest.symbol.isin(table.symbol)
    manifest['identity'] = 'unverified'
    manifest.to_csv(target/'catalog.csv',index=False)
    print(len(table),'local /',len(manifest),'catalog entries')
    print(table[['expected','seen','unobserved','full_grid','absent','partial','duplicates']].sum())
    print('reference sessions',len(s),'earliest',table['first'].dropna().min(),
          'latest',table['last'].dropna().max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['raw','metadata','target']:
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    audit(args.raw,args.metadata,args.target)
