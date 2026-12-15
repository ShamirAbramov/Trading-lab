"""Reproduce a bounded local inventory and create a zero-copy development view."""
import argparse
import hashlib
import re
from pathlib import Path
import duckdb
import fetch
from coverage_audit import audit


def batch(readme):
    head=readme.read_text().split('- config_name: sp500')[0]
    symbols=set(re.findall(r'/([A-Z]+)\.parquet',head))
    if len(symbols)!=122 or '- config_name: nas100' not in head:
        raise ValueError('source group changed')
    return sorted(symbols | set(fetch.STOCK) | set(fetch.ETF))


def index_store(root):
    path=root/'minute_index.duckdb'

    with duckdb.connect(str(path)) as db:
        db.execute("SET TimeZone='UTC'")
        db.execute("BEGIN")
        for name in ('catalog','per_symbol','per_year'):
            db.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_csv_auto(?)',
                       [str(root/'inventory'/(name+'.csv'))])
        files=[]
        for symbol,digest in db.execute("SELECT symbol,digest FROM per_symbol ORDER BY symbol").fetchall():
            if not re.fullmatch(r'[A-Za-z0-9.-]+',symbol):
                raise ValueError('invalid symbol')
            path=root.resolve()/'raw'/(symbol+'.parquet')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('changed input '+symbol)
            files.append("'"+str(path).replace("'","''")+"'")
        raw='['+','.join(files)+']'
        db.execute(f"""CREATE OR REPLACE VIEW development_minutes AS
            SELECT symbol, ts, open, high, low, close, volume
            FROM read_parquet({raw})
            WHERE ts >= TIMESTAMPTZ '2006-12-15 00:00:00+00'
            AND ts < TIMESTAMPTZ '2024-01-01 00:00:00+00'""")
        db.execute('COMMIT')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('store',type=Path)
    parser.add_argument('metadata',type=Path)
    parser.add_argument('readme',type=Path)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    symbols=batch(args.readme)
    raw=args.store/'raw'
    if args.download:
        original=fetch.ETF,fetch.STOCK
        try:
            fetch.ETF,fetch.STOCK=[],symbols
            fetch.download(raw)
        finally:
            fetch.ETF,fetch.STOCK=original
    missing=[s for s in symbols if not (raw/(s+'.parquet')).exists()]
    if missing:
        print('Unfetched:',missing)
    audit(raw,args.metadata,args.store/'inventory')
    index_store(args.store)
