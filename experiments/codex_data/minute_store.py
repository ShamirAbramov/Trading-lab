"""Reproduce a bounded local inventory and create a verified development snapshot."""
import argparse
import shutil
import tempfile
import hashlib
import re
from pathlib import Path
import duckdb
if __package__:
    from . import fetch
    from .coverage_audit import audit
else:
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
        rows = db.execute("SELECT symbol,digest FROM per_symbol ORDER BY symbol").fetchall()
        if not rows:
            raise ValueError("empty manifest")
        symbols, files = set(), set()
        raw = (root / "raw").resolve()
        db.execute("DROP VIEW IF EXISTS development_minutes")
        db.execute("DROP TABLE IF EXISTS development_snapshot")
        with tempfile.TemporaryDirectory() as folder:
            for symbol, digest in rows:
                if not isinstance(symbol, str) or not re.fullmatch(r'[A-Za-z0-9.-]+', symbol):
                    raise ValueError("invalid symbol")
                source = (raw / (symbol + ".parquet")).resolve(strict=True)
                stat = source.stat()
                identity = (stat.st_dev, stat.st_ino)
                if source.parent != raw or symbol in symbols or identity in files:
                    raise ValueError("duplicate or external manifest entry")
                symbols.add(symbol)
                files.add(identity)
                # Read only a private copy of the exact bytes that passed validation.
                staged = Path(folder) / f"{len(files)}.parquet"
                shutil.copyfile(source, staged)
                with staged.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError("changed input " + symbol)
                db.execute("CREATE OR REPLACE TEMP TABLE bars AS SELECT symbol, ts, open, high, low, close, volume FROM read_parquet(?)", [str(staged)])
                staged.unlink()
                if db.execute("SELECT 1 FROM bars WHERE symbol IS DISTINCT FROM ? OR ts IS NULL LIMIT 1", [symbol]).fetchone():
                    raise ValueError("invalid bar identity " + symbol)
                if db.execute("SELECT 1 FROM bars GROUP BY ts HAVING count(*) > 1 LIMIT 1").fetchone():
                    raise ValueError("duplicate timestamp " + symbol)
                if len(files) == 1:
                    db.execute("CREATE TABLE development_snapshot AS SELECT * FROM bars LIMIT 0")
                db.execute("""INSERT INTO development_snapshot SELECT * FROM bars
                    WHERE ts >= TIMESTAMPTZ '2006-12-15 00:00:00+00'
                    AND ts < TIMESTAMPTZ '2024-01-01 00:00:00+00'""")
        db.execute("CREATE VIEW development_minutes AS SELECT * FROM development_snapshot")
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
