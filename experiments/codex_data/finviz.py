"""Only for files the user is authorized to retain. Never contacts Finviz."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import duckdb


def ingest(db, raw):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
    fields = reader.fieldnames or []
    if 'Ticker' not in fields or len(fields)!=len(set(fields)) or not all(fields):
        raise ValueError('Expected unique, nonempty Finviz headers including Ticker')
    digest = hashlib.sha256(raw).hexdigest()
    records = {}
    for row in reader:
        ticker = row.get('Ticker','')
        if None in row or None in row.values() or not re.fullmatch('[A-Z][A-Z0-9.-]{0,14}',ticker):
            raise ValueError('Invalid row or symbol')
        if ticker in records:
            raise ValueError('Repeated ticker in snapshot')
        records[ticker] = json.dumps(row,ensure_ascii=False)
    if not records:
        raise ValueError('No records')
    db.execute("""CREATE TABLE IF NOT EXISTS snapshots(
        digest VARCHAR, ticker VARCHAR, available_at TIMESTAMPTZ DEFAULT current_timestamp,
        raw_fields JSON, PRIMARY KEY(digest,ticker))""")
    db.execute('BEGIN')
    try:
        if db.execute('SELECT 1 FROM snapshots WHERE digest=? LIMIT 1',[digest]).fetchone():
            db.execute('ROLLBACK')
            return 0
        db.executemany('INSERT INTO snapshots(digest,ticker,raw_fields) VALUES (?,?,?)',
                       [(digest,k,v) for k,v in records.items()])
        db.execute('COMMIT')
    except Exception:
        db.execute('ROLLBACK')
        raise
    return len(records)


if __name__ == '__main__':
    with duckdb.connect(str(Path(sys.argv[1])/'finviz.duckdb')) as con:
        print(ingest(con, Path(sys.argv[2]).read_bytes()), 'new rows')
