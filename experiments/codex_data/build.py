"""Build a research-only day panel, keeping absent sessions explicit."""
from pathlib import Path
import hashlib
import sys
import duckdb
import exchange_calendars as xc
import pandas as pd
if __package__:
    from .fetch import ETF, STOCK, REV
else:
    from fetch import ETF, STOCK, REV


def calendar():
    s = xc.get_calendar('XNYS', start='2016-01-01', end='2023-12-31').schedule
    s = s[['open','close']].rename(columns={'open':'start_ts','close':'end_ts'})
    s['session'] = s.index.date
    s['expected'] = ((s.end_ts - s.start_ts).dt.total_seconds()/60).astype(int)
    return s.reset_index(drop=True)


def aggregate(db, symbol, path):
    db.execute("""
        INSERT INTO daily
        WITH ticks AS (
          SELECT *, CAST(ts AS DATE) AS session FROM read_parquet(?)
          WHERE ts >= '2016-01-01 00:00:00+00' AND ts < '2024-01-01 00:00:00+00'
          AND symbol = ?
        ), bars AS (
          SELECT session, count(*) AS n, count(DISTINCT ts) AS distinct_n,
            count(*) FILTER (WHERE NOT coalesce(
                ts=date_trunc('minute',ts) AND isfinite(open) AND isfinite(close)
                AND isfinite(high) AND isfinite(low) AND isfinite(volume) AND volume>=0
                AND low>0 AND low<=least(open,close) AND high>=greatest(open,close)
                AND open IS NOT NULL AND close IS NOT NULL, false)) AS invalid,
            max(open) FILTER (WHERE ts=start_ts) AS opening,
            max(high) AS hi, min(low) AS lo,
            max(close) FILTER (WHERE ts=end_ts-INTERVAL 1 MINUTE) AS closing,
            sum(volume) AS vol
          FROM ticks JOIN sessions USING(session)
          WHERE ts>=start_ts AND ts<end_ts GROUP BY session
        )
        SELECT ?, session, end_ts, expected, coalesce(n,0), coalesce(distinct_n,0),
            coalesce(invalid,0), opening, hi, lo, closing, vol,
            CASE WHEN n IS NULL THEN 'absent'
                 WHEN n<>distinct_n THEN 'duplicate'
                 WHEN invalid>0 THEN 'invalid'
                 WHEN n<>expected THEN 'partial'
                 WHEN vol<=0 THEN 'zero_volume'
                 ELSE 'complete' END
        FROM sessions LEFT JOIN bars USING(session)
    """, [str(path), symbol, symbol])


def setup(db, grid):
    db.execute("SET TimeZone='UTC'")
    db.execute("SET threads=3")
    db.register('grid', grid)
    db.execute('CREATE TABLE sessions AS FROM grid')
    db.execute('''CREATE TABLE daily(symbol VARCHAR, session DATE, close_time TIMESTAMPTZ,
       expected INTEGER, observed INTEGER, distinct_n INTEGER, invalid INTEGER,
       opening DOUBLE, high DOUBLE, low DOUBLE, closing DOUBLE, volume DOUBLE,
       quality VARCHAR, PRIMARY KEY(symbol,session))''')
    db.execute('''CREATE TABLE sources(symbol VARCHAR PRIMARY KEY, kind VARCHAR,
       revision VARCHAR, sha256 VARCHAR, finviz_url VARCHAR)''')
    db.execute("""CREATE VIEW complete_days AS SELECT * FROM daily WHERE quality='complete'""")
    db.execute("""CREATE VIEW closing_pairs AS
       WITH prices AS (
         SELECT symbol,session,quality,closing,
           CASE WHEN quality IN ('complete','partial') AND closing IS NOT NULL
                THEN closing END AS valid_close
         FROM daily
       ), paired AS (
         SELECT *, lag(valid_close) OVER w AS previous_close,
                   lag(quality) OVER w AS previous_quality
         FROM prices WINDOW w AS (PARTITION BY symbol ORDER BY session)
       )
       SELECT symbol, session, quality, previous_quality, valid_close, previous_close,
              valid_close / previous_close - 1 AS unchecked_price_return
       FROM paired WHERE valid_close IS NOT NULL AND previous_close IS NOT NULL""")
    db.execute("""CREATE VIEW returns_review AS
       WITH p AS (SELECT *, lag(closing) OVER w AS prev_close, lag(quality) OVER w AS prev_quality
                  FROM daily WINDOW w AS (PARTITION BY symbol ORDER BY session))
       SELECT symbol,session,quality,
         CASE WHEN quality='complete' AND prev_quality='complete'
              THEN closing/prev_close-1 END AS raw_price_return,
         abs(opening/prev_close-1)>=0.25 AS review_gap FROM p""")


    db.execute("""CREATE VIEW review_queue AS
        SELECT p.symbol,p.session,p.unchecked_price_return,r.review_gap
        FROM closing_pairs p JOIN returns_review r USING(symbol,session)
        WHERE abs(p.unchecked_price_return)>=0.25 OR r.review_gap""")
    db.execute("""CREATE VIEW screened_intervals AS
        SELECT p.* FROM closing_pairs p ANTI JOIN review_queue q USING(symbol,session)""")


def build(folder):
    dest = folder / 'panel.duckdb'
    tmp = folder / 'build.duckdb'
    if tmp.exists():
        raise FileExistsError(tmp)
    with duckdb.connect(str(tmp)) as db:
        setup(db, calendar())
        for symbol in ETF+STOCK:
            path = folder / 'raw' / (symbol+'.parquet')
            if not path.exists():
                raise FileNotFoundError(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            db.execute('INSERT INTO sources VALUES (?,?,?,?,?)',
                       [symbol,'ETF' if symbol in ETF else 'stock',REV,digest,
                        'https://finviz.com/quote.ashx?t='+symbol])
            aggregate(db, symbol, path)
            print(symbol,flush=True)
        summary = db.sql("""SELECT symbol,kind, min(session) FILTER (observed>0) AS first_seen,
              count(*) FILTER (quality='complete') AS complete_days,
              count(*) FILTER (quality='partial') AS partial_days,
              count(*) FILTER (quality='absent') AS absent_days,
              sum(observed) AS minutes,finviz_url,sha256
              FROM daily JOIN sources USING(symbol) GROUP BY ALL ORDER BY symbol""").df()
        summary.to_csv(folder/'coverage.csv',index=False)
    tmp.replace(dest)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
